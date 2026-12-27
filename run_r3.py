"""Train one shared R3 policy. Use --test after the last training stage."""
import argparse
import csv
import json
from pathlib import Path
import torch
import config as C
from demand_cases import splits, fingerprint
from transit_rl.data import load_initial_network, load_hourly_demands, load_road_network
from transit_rl.service.frequency import calculate_fleet
from transit_rl.service.evaluator import evaluate_network
from transit_rl.evaluation import evaluate_agent, create_environment
from transit_rl.agent import GNNDoubleDQNAgent
from transit_rl.encoding import GraphStateEncoder
from transit_rl.training import save_csv
import train


def report(folder, seed, day):
    graph = load_road_network(C.ROAD_NETWORK_PATH)
    initial = load_initial_network(C.INITIAL_NETWORK_PATH)
    train_days, valid, test = splits(day)
    cfg = json.loads((folder/"config_snapshot.json").read_text())
    expected = train.experiment_config("combined",seed,"R3")
    expected.update(train_days=fingerprint(train_days),validation_days=fingerprint(valid))
    if cfg != expected:
        raise ValueError("Training settings or data mismatch")
    enc = GraphStateEncoder(graph,max_stops=C.MAX_STOPS)
    agent = GNNDoubleDQNAgent(seed=seed)
    summary, hourly, plans, fixed = [], [], [], []
    cases = {"Original":day, **test}
    for name, matrices in cases.items():
        for hour,od in enumerate(matrices):
            x = evaluate_network(graph,initial,od)
            fixed.append(dict(scenario=name,hour=hour,fleet=x["fleet"],feasible=x["feasible"],
                              coverage=x["served_ratio"],vehicle_minutes=x["vehicle_minutes"]))
    peaks = []
    for label in ("best","latest"):
        weights = torch.load(folder/f"{label}_model.pth",map_location="cpu",weights_only=True)
        agent.online_network.load_state_dict(weights)
        for name, matrices in cases.items():
            env = create_environment(graph,initial,matrices,"combined","R3")
            def collect(hour,x):
                buses = calculate_fleet(graph,x["state"],x["frequencies"])
                assert sum(buses.values()) == x["fleet"] <= C.MAX_FLEET
                for i, stops in enumerate(x["state"],1):
                    f = x["frequencies"][i]
                    plans.append(dict(model=label,scenario=name,hour=hour,route=i,
                        stops=" -> ".join(map(str,stops)),buses=buses[i],frequency_per_hour=f,
                        headway_minutes=60/f,changed_from_initial=stops!=initial[i-1]))
            metrics, rows = evaluate_agent(env,enc,agent,on_commit=collect)
            summary.append(dict(model=label,scenario=name,**metrics))
            hourly.extend(dict(model=label,scenario=name,**x) for x in rows)
            print(label,name,metrics["completed_hours"],metrics["target_hours"],
                  round(metrics["weighted_coverage"],4),flush=True)
        # Match the earlier isolated +10% tests even if the full day stops early.
        for clock in (8,17):
            od = test["test_110"][clock]
            env = create_environment(graph,initial,[od],"combined","R3")
            state = env.reset()
            with torch.no_grad():
                while state is not None:
                    encoded = enc.encode_state(dict(state, hour=clock))
                    action = agent.select_action(encoded,env.get_valid_actions(),explore=False)
                    state, _, done, info = env.step(action)
                    if done:
                        break
            x = info["evaluation"]
            ok = info["committed"]
            peaks.append(dict(model=label,hour=clock,demand=sum(od.values()),committed=ok,
                              fleet=x["fleet"] if ok else None,coverage=x["served_ratio"] if ok else None,
                              target_met=ok and x["served_ratio"]>=C.COVERAGE_TARGET,
                              routes=json.dumps(x["state"]) if ok else None))
    save_csv(folder/"isolated_plus10.csv",peaks)
    save_csv(folder/"fixed_hourly.csv",fixed)
    save_csv(folder/"test_summary.csv",summary)
    save_csv(folder/"test_hourly.csv",hourly)
    with (folder/"service_plans.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames="model scenario hour route stops buses frequency_per_hour headway_minutes changed_from_initial".split())
        writer.writeheader()
        writer.writerows(plans)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--episodes",type=int,default=C.EPISODES)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    C.RESULTS_DIR=args.output.resolve()
    name=f"R3_multi_seed{args.seed}"
    folder=C.RESULTS_DIR/name
    torch.set_num_threads(1)
    day=load_hourly_demands(C.HOURLY_DEMAND_DIR)
    sets=splits(day)
    hashes=[v for cases in sets for v in fingerprint(cases).values()]
    if len(hashes)!=len(set(hashes)):
        raise ValueError("Duplicate scenarios across the experiment")
    if args.test:
        report(folder,args.seed,day)
        return
    flags=["--episodes",str(args.episodes),"--seed",str(args.seed),"--run-name",name,
           "--reward","R3","--variant","combined"]
    if (folder/"checkpoint.pth").is_file():
        flags.append("--resume")
    train.main(flags)
    save_csv(folder/"scenario_manifest.csv",[
        dict(split=split,scenario=n,hour=h,demand=sum(d.values()),day_sha256=fp[n])
        for split,cases in zip(("train","validation","test"),sets)
        for fp in [fingerprint(cases)] for n,ds in cases.items() for h,d in enumerate(ds)])


if __name__=="__main__":
    main()
