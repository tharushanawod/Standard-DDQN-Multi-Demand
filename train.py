"""Train the expert-independent GNN + Double DQN agent."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
import config as C
from transit_rl.agent import GNNDoubleDQNAgent
from transit_rl.data import (load_road_network, load_hourly_demands,
                             load_initial_network, validate_initial_network,
                             validate_demands)
from transit_rl.encoding import GraphStateEncoder
from demand_cases import splits, fingerprint
from transit_rl.evaluation import create_environments, evaluate_all
from transit_rl.replay import Experience
from transit_rl.training import train_episode


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def append_csv(path, rows):
    if not rows:
        return
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def trim_csv(path, last_episode):
    """Discard logs from episodes beyond the last durable checkpoint."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["episode"]) <= last_episode]
    if fields:
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def checkpoint_key(summary):
    return tuple(summary[name] for name in (
        "worst_completed_hours", "total_completed_hours", "worst_target_hours",
        "total_target_hours", "worst_daily_coverage", "average_daily_coverage",
        "average_reward")) + (-summary["total_exact_evaluations"],)


def experiment_config(variant, seed, reward=C.REWARD_VARIANT):
    # Run length and logging cadence may be changed on resume; model settings may not.
    settings = {k: v for k, v in vars(C).items()
                if k.isupper() and isinstance(v, (int, float, str, bool, dict))
                and k not in {"EPISODES", "EVALUATE_EVERY", "CHECKPOINT_EVERY",
                              "ENVIRONMENT_VARIANT", "SEED"}}
    # R3-only coefficients must not invalidate earlier R0/R1/R2 checkpoints.
    if reward != "R3":
        settings.pop("W_R3_FLEET")
        settings.pop("W_R3_OPERATING_TIME")
    settings.update(variant=variant, seed=seed, REWARD_VARIANT=reward)
    paths = [C.ROAD_NETWORK_PATH, C.INITIAL_NETWORK_PATH] + [
        C.HOURLY_DEMAND_DIR / f"od_hour_{hour:02d}.csv" for hour in range(C.HOURS_PER_DAY)]
    settings["data_sha256"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    return settings


def save_checkpoint(path, agent, episode, scenario_rng, scenario_order,
                    best_key, best_episode, best_weights, statistics, settings):
    # Serialize Experience as plain dictionaries, so safe weights-only loading works.
    legacy = agent.legacy_decay_steps is not None
    payload = {
        "version": 1 if legacy else 2, "episode": episode, "settings": settings,
        "online": agent.online_network.state_dict(),
        "target": agent.target_network.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "replay": [vars(exp) for exp in agent.replay_buffer.buffer],
        "epsilon": agent.epsilon, ("epsilon_steps" if legacy else "environment_steps"): agent.environment_steps,
        "learning_steps": agent.learning_steps,
        "agent_rng": agent.rng.getstate(),
        "replay_rng": agent.replay_buffer.rng.getstate(),
        "scenario_rng": scenario_rng.getstate(), "scenario_order": scenario_order,
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "best_key": best_key, "best_episode": best_episode,
        "best_weights": best_weights, "statistics": statistics,
    }
    atomic_save(payload, path)
    atomic_save(payload["online"], path.parent / "latest_model.pth")
    atomic_save(best_weights, path.parent / "best_model.pth")


def restore_agent(agent, payload, scenario_rng):
    agent.online_network.load_state_dict(payload["online"])
    agent.target_network.load_state_dict(payload["target"])
    agent.optimizer.load_state_dict(payload["optimizer"])
    agent.replay_buffer.buffer.extend(Experience(**exp) for exp in payload["replay"])
    agent.epsilon = payload["epsilon"]
    if payload["version"] == 1:
        agent.legacy_decay_steps = payload["settings"]["EPSILON_DECAY_STEPS"]
        agent.environment_steps = payload["epsilon_steps"]
    else:
        agent.environment_steps = payload["environment_steps"]
    agent.learning_steps = payload["learning_steps"]
    agent.rng.setstate(payload["agent_rng"])
    agent.replay_buffer.rng.setstate(payload["replay_rng"])
    scenario_rng.setstate(payload["scenario_rng"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"])


def validate_config():
    if not 0 <= C.HOURLY_GAMMA <= 1 or C.EDIT_GAMMA != 1:
        raise ValueError("Hourly gamma must be in [0,1]; edit gamma must be 1 for reward telescoping.")
    if not 0 <= C.EPSILON_END <= C.EPSILON_START <= 1:
        raise ValueError("Invalid epsilon range.")
    if C.BUFFER_CAPACITY < max(C.BATCH_SIZE, C.WARMUP_STEPS):
        raise ValueError("Replay capacity must cover warmup and batch size.")
    if not 0 <= C.COVERAGE_TARGET <= 1 or C.MAX_FLEET <= 0:
        raise ValueError("Invalid coverage or fleet constraint.")
    if C.EPSILON_DECAY_EPISODES < 2:
        raise ValueError("EPSILON_DECAY_EPISODES must be at least 2.")
    if min(C.BATCH_SIZE, C.TRAIN_EVERY,
           C.TARGET_UPDATE_INTERVAL, C.EVALUATION_BUDGET, C.TORCH_THREADS,
           C.FREQUENCY_MAX_ITERATIONS, C.HOURS_PER_DAY) <= 0:
        raise ValueError("Training/evaluation intervals must be positive.")
    if not C.DEMAND_FACTORS or any(f < 0 for f in C.DEMAND_FACTORS.values()):
        raise ValueError("Invalid demand factors.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=C.EPISODES,
                        help="Total number of episodes, including those already completed on resume")
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--variant", choices=["normal", "coverage", "combined"],
                        default=C.ENVIRONMENT_VARIANT)
    parser.add_argument("--reward", choices=C.REWARD_VARIANTS, default=C.REWARD_VARIANT)
    parser.add_argument("--run-name", help="Subfolder of results/")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-every", type=int, default=C.EVALUATE_EVERY)
    parser.add_argument("--checkpoint-every", type=int, default=C.CHECKPOINT_EVERY)
    args = parser.parse_args(argv)
    if args.run_name is None:
        args.run_name = "main" if args.reward == "R0" else f"main_{args.reward}"
    print(f"Reward {args.reward} | Seed {args.seed} | Environment {args.variant}")
    validate_config()
    if min(args.episodes, args.eval_every, args.checkpoint_every) < 1:
        parser.error("Episode count and intervals must be positive.")
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use a simple run name, not a path.")
    torch.set_num_threads(C.TORCH_THREADS)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    graph = load_road_network(C.ROAD_NETWORK_PATH)
    demands = load_hourly_demands(C.HOURLY_DEMAND_DIR)
    routes = load_initial_network(C.INITIAL_NETWORK_PATH)
    validate_initial_network(graph, routes)
    validate_demands(graph, demands)
    scenarios, validation, _ = splits(demands)
    validation_envs = create_environments(graph, routes, validation, args.variant, args.reward)
    environments = create_environments(graph, routes, scenarios, args.variant, args.reward)
    encoder = GraphStateEncoder(graph, max_stops=C.MAX_STOPS)
    agent = GNNDoubleDQNAgent(seed=args.seed)
    scenario_rng = random.Random(args.seed)
    settings = experiment_config(args.variant, args.seed, args.reward)
    settings["train_days"] = fingerprint(scenarios)
    settings["validation_days"] = fingerprint(validation)
    output = C.RESULTS_DIR / args.run_name
    checkpoint = output / "checkpoint.pth"
    logs = ["training_history.csv", "hourly_records.csv", "evaluation_history.csv",
            "evaluation_summary.csv", "evaluation_hourly.csv"]

    def evaluate(episode):
        summary, records, hourly = evaluate_all(validation_envs, encoder, agent, episode, args.variant)
        append_csv(output / "evaluation_history.csv", records)
        append_csv(output / "evaluation_summary.csv", [summary])
        append_csv(output / "evaluation_hourly.csv", hourly)
        return summary

    if args.resume:
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["version"] == 1:
            # Keep the original schedule and validate all other training settings.
            steps = payload["settings"].get("EPSILON_DECAY_STEPS")
            if not isinstance(steps, int) or steps <= 0:
                raise ValueError("Invalid legacy epsilon schedule.")
            settings.pop("EPSILON_DECAY_EPISODES")
            settings["EPSILON_DECAY_STEPS"] = steps
            print("Legacy checkpoint retains step-based epsilon. Use a fresh run for episode decay.")
        if payload["settings"] != settings or payload["version"] not in (1, 2):
            raise ValueError("Checkpoint settings/data differ. Restore the original config or start a new run.")
        restore_agent(agent, payload, scenario_rng)
        last_episode = payload["episode"]
        scenario_order = payload["scenario_order"]
        best_key, best_episode = payload["best_key"], payload["best_episode"]
        best_weights, statistics = payload["best_weights"], payload["statistics"]
        for name in logs:
            trim_csv(output / name, last_episode)
        atomic_save(best_weights, output / "best_model.pth")
        atomic_save(agent.online_network.state_dict(), output / "latest_model.pth")
        del payload
        print(f"Resumed from episode {last_episode}; replay size {len(agent.replay_buffer)}")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"{output} already contains a run; use --resume or a new --run-name.")
        output.mkdir(parents=True, exist_ok=True)
        (output / "config_snapshot.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        last_episode = 0
        scenario_order = []
        statistics = {name: {"episodes": 0, "feasible_episodes": 0,
                             "coverage_successful_episodes": 0} for name in scenarios}
        print("Expert demonstrations: 0 | Initial replay buffer: 0")
        baseline = evaluate(0)
        best_key, best_episode = checkpoint_key(baseline), 0
        best_weights = {k: v.detach().clone() for k, v in agent.online_network.state_dict().items()}
        save_checkpoint(checkpoint, agent, 0, scenario_rng, scenario_order,
                        best_key, best_episode, best_weights, statistics, settings)

    if args.episodes < last_episode:
        raise ValueError("Total episodes is less than the saved episode.")
    for episode in range(last_episode + 1, args.episodes + 1):
        if not scenario_order:
            scenario_order = list(environments)
            scenario_rng.shuffle(scenario_order)
        name = scenario_order.pop()
        env = environments[name]
        record, hourly = train_episode(env, encoder, agent, episode, C.TRAIN_EVERY)
        target_hours = sum(r["committed"] and r["coverage"] >= C.COVERAGE_TARGET for r in hourly)
        append_csv(output / "training_history.csv", [{"scenario": name, **record, "target_hours": target_hours}])
        append_csv(output / "hourly_records.csv", [{"scenario": name, **r} for r in hourly])
        stats = statistics[name]
        stats["episodes"] += 1
        stats["feasible_episodes"] += int(record["completed_hours"] == len(env.hourly_demands))
        stats["coverage_successful_episodes"] += int(target_hours == len(env.hourly_demands))
        print(f"Episode {episode:05d} | {name} | Hours {record['completed_hours']}/{C.HOURS_PER_DAY} | "
              f"Target {target_hours}/{C.HOURS_PER_DAY} | Reward {record['total_reward']:.6f} | "
              f"Steps {record['steps']} | Epsilon {agent.epsilon:.4f} | "
              f"Time {record['execution_time']:.2f}s", flush=True)
        if episode % args.eval_every == 0 or episode == args.episodes:
            summary = evaluate(episode)
            key = checkpoint_key(summary)
            if key > best_key:
                best_key, best_episode = key, episode
                best_weights = {k: v.detach().clone() for k, v in agent.online_network.state_dict().items()}
                atomic_save(best_weights, output / "best_model.pth")
                print("New best checkpoint:", best_episode)
        if episode % args.checkpoint_every == 0 or episode == args.episodes:
            save_checkpoint(checkpoint, agent, episode, scenario_rng, scenario_order,
                            best_key, best_episode, best_weights, statistics, settings)
            print("Saved resume checkpoint:", episode, flush=True)
    with (output / "scenario_training_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["scenario", "episodes", "feasible_episodes", "coverage_successful_episodes",
                  "feasibility_success_rate", "coverage_success_rate"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, stats in statistics.items():
            count = max(1, stats["episodes"])
            writer.writerow({"scenario": name, **stats,
                             "feasibility_success_rate": stats["feasible_episodes"] / count,
                             "coverage_success_rate": stats["coverage_successful_episodes"] / count})
    print(f"Done | Best episode: {best_episode} | Steps: {agent.environment_steps} | Updates: {agent.learning_steps}")
    print("Results:", output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Resume from the last completed checkpoint using --resume. Unsaved episodes will be replayed.")
