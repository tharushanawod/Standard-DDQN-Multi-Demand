import csv
from time import perf_counter
from statistics import mean
from math import isclose
from config import HOURLY_GAMMA, REWARD_CHECK_TOLERANCE

def train_episode(
    env,
    encoder,
    agent,
    episode,
    train_every
):

    start = perf_counter()

    agent.start_episode(episode)
    state = env.reset()

    encoded_state = encoder.encode_state(state)

    valid_actions = env.get_valid_actions()

    done = False

    steps = 0
    completed_hours = 0
    forced_finishes = 0

    total_reward = 0.0
    total_base_reward = 0.0
    discounted_reward = 0.0
    hour_reward = 0.0

    exact_evaluations = 0
    evaluation_attempts = 0

    selection_time = 0.0
    learning_time = 0.0

    losses = []
    hourly_records = []

    while not done:

        # 1. Select action

        action_start = perf_counter()

        action = agent.select_action(
            encoded_state,
            valid_actions,
            explore=True
        )

        selection_time += (
            perf_counter() - action_start
        )

        # 2. Execute action

        next_state, reward, done, info = env.step(
            action
        )

        steps += 1

        total_reward += reward

        hour_reward += reward

        # 3. Encode next state

        if done:

            encoded_next_state = None
            next_actions = []

        else:

            encoded_next_state = encoder.encode_state(
                next_state
            )

            next_actions = env.get_valid_actions()

        # 4. Store experience

        agent.replay_buffer.push(
            state=encoded_state,
            action=action,
            reward=reward,
            next_state=encoded_next_state,
            done=done,
            next_actions=next_actions,
            event=info["event"]
        )

        # 5. Count all training actions, including FINISH_HOUR.
        agent.record_environment_step()

        # 6. Train agent

        if agent.environment_steps % train_every == 0:

            learning_start = perf_counter()

            loss = agent.learn()

            learning_time += (
                perf_counter() - learning_start
            )

            if loss is not None:

                losses.append(loss)

        # 7. Record completed hourly decision

        if info["event"] == "FINISH_HOUR":

            base_reward = info["base_reward"]

            if not isclose(
                hour_reward,
                base_reward,
                rel_tol=REWARD_CHECK_TOLERANCE,
                abs_tol=REWARD_CHECK_TOLERANCE
            ):

                raise AssertionError(
                    "Hourly reward consistency failed."
                )

            total_base_reward += base_reward

            discounted_reward += (
                HOURLY_GAMMA ** info["hour"]
            ) * base_reward

            hour_reward = 0.0

            result = info["evaluation"]

            exact_evaluations += info[
                "exact_evaluations"
            ]

            evaluation_attempts += info[
                "evaluations_used"
            ]

            if info["committed"]:

                completed_hours += 1

            if info["forced_finish"]:

                forced_finishes += 1

            hourly_records.append({
                "episode": episode,
                "hour": info["hour"],
                "fleet": result["fleet"],
                "coverage": result["served_ratio"],
                "feasible": result["feasible"],
                "committed": info["committed"],
                "edits": info["edits_used"],
                "evaluation_attempts":
                    info["evaluations_used"],
                "exact_evaluations":
                    info["exact_evaluations"],
                "forced_finish":
                    info["forced_finish"],
                "reward": base_reward
            })

        # 8. Move to next state

        encoded_state = encoded_next_state
        valid_actions = next_actions

    execution_time = perf_counter() - start

    episode_record = {
        "episode": episode,
        "total_reward": total_reward,
        "total_base_reward": total_base_reward,
        "discounted_reward": discounted_reward,
        "steps": steps,
        "completed_hours": completed_hours,
        "forced_finishes": forced_finishes,
        "evaluation_attempts": evaluation_attempts,
        "exact_evaluations": exact_evaluations,
        "average_loss": mean(losses) if losses else None,
        "episode_learning_updates": len(losses),
        "learning_steps": agent.learning_steps,
        "epsilon": agent.epsilon,
        "buffer_size": len(agent.replay_buffer),
        "selection_time": selection_time,
        "learning_time": learning_time,
        "execution_time": execution_time
    }

    return episode_record, hourly_records


def save_csv(path, records):

    if not records:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)
