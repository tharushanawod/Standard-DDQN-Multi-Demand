from time import perf_counter
import torch
from config import (REWARD_VARIANT, DEMAND_FACTORS, MAX_STOPS, EVALUATION_BUDGET,
                    COVERAGE_TARGET, PREVENT_REVISITS)
from transit_rl.environment import ScalableTransitEnvironment, ConstraintAwareEnvironment
from transit_rl.actions import FINISH_HOUR

def create_scenarios(original_demands):

    scenarios = {}

    for name, factor in DEMAND_FACTORS.items():

        scenarios[name] = [
            {
                pair: round(passengers * factor)
                for pair, passengers in demand.items()
            }
            for demand in original_demands
        ]

    return scenarios


# ==================================================
# Environment creation
# ==================================================

def create_environment(
    graph,
    routes,
    demands,
    variant,
    reward_variant=REWARD_VARIANT
):

    settings = {
        "max_stops": MAX_STOPS,

        "evaluation_budget": EVALUATION_BUDGET,

        "reward_variant": reward_variant
    }

    if variant == "normal":

        return ScalableTransitEnvironment(
            graph,
            demands,
            routes,
            **settings
        )

    return ConstraintAwareEnvironment(
        graph,
        demands,
        routes,

        prevent_revisits=(
            variant == "combined" and PREVENT_REVISITS
        ),

        **settings
    )


def create_environments(
    graph,
    routes,
    scenarios,
    variant,
    reward_variant=REWARD_VARIANT
):

    return {
        name: create_environment(
            graph,
            routes,
            demands,
            variant,
            reward_variant
        )
        for name, demands in scenarios.items()
    }


# ==================================================
# Greedy evaluation
# ==================================================

@torch.no_grad()
def evaluate_agent(env, encoder, agent, on_commit=None):

    start = perf_counter()

    state = env.reset()

    agent.online_network.eval()

    done = False

    steps = 0

    completed_hours = 0
    target_hours = 0
    fallback_hours = 0

    total_reward = 0.0
    total_served = 0.0
    travel_minutes = waiting_minutes = transition_sum = 0.0

    total_attempts = 0
    total_exact = 0

    failed_hour = None

    hourly_records = []

    total_demand = sum(
        sum(demand.values())
        for demand in env.hourly_demands
    )

    while not done:

        hour = state["hour"]

        encoded_state = encoder.encode_state(
            state
        )

        valid_actions = env.get_valid_actions()

        action = agent.select_action(
            encoded_state,
            valid_actions,
            explore=False
        )

        next_state, reward, done, info = (
            env.step(action)
        )

        total_reward += reward

        steps += 1

        # Check the action directly.
        # Do not depend on the event string.

        if action == FINISH_HOUR:

            result = info["evaluation"]

            committed = info["committed"]

            coverage = result["served_ratio"]

            target_met = (
                committed
                and coverage >= COVERAGE_TARGET
            )

            attempts = info["evaluations_used"]

            exact = info["exact_evaluations"]

            total_attempts += attempts
            total_exact += exact

            if committed:
                if on_commit is not None:
                    on_commit(hour, result)

                completed_hours += 1

                demand = sum(
                    env.hourly_demands[hour].values()
                )

                total_served += demand * coverage
                travel_minutes += result["travel_time"]["total"]
                waiting_minutes += result["travel_time"]["waiting"]
                transition_sum += info["reward_components"]["transition_cost"]

                if target_met:

                    target_hours += 1

                else:

                    fallback_hours += 1

            else:

                failed_hour = hour

            hourly_records.append({
                "hour": hour,

                "fleet": result["fleet"],

                "coverage": coverage,

                "committed": committed,

                "target_met": target_met,

                "fallback_used": (
                    committed and not target_met
                ),

                "edits": info["edits_used"],

                "evaluation_attempts": attempts,

                "exact_evaluations": exact,

                "repeated_attempts": attempts - exact,

                "forced_finish": info["forced_finish"],

                "base_reward": info["base_reward"]
            })

        state = next_state

    # Detect missing hourly records.

    assert hourly_records, (
        "No hourly records were generated."
    )

    assert (
        len(hourly_records)
        == completed_hours + int(failed_hour is not None)
    )

    summary = {
        "completed_hours": completed_hours,

        "target_hours": target_hours,

        "fallback_hours": fallback_hours,

        "weighted_coverage": (
            total_served / total_demand
            if total_demand else 0.0
        ),

        "minimum_completed_coverage": min(
            (
                row["coverage"]
                for row in hourly_records
                if row["committed"]
            ),
            default=0.0
        ),

        "unserved": total_demand - total_served,
        "avg_travel_min": travel_minutes / total_served if total_served else None,
        "avg_wait_min": waiting_minutes / total_served if total_served else None,
        "avg_transition": transition_sum / completed_hours if completed_hours else None,
        "avg_fleet": (sum(r["fleet"] for r in hourly_records if r["committed"])
                      / completed_hours if completed_hours else None),
        "max_fleet": max((r["fleet"] for r in hourly_records if r["committed"]), default=None),
        "reward": total_reward,

        "steps": steps,

        "evaluation_attempts": total_attempts,

        "exact_evaluations": total_exact,

        "repeated_attempts": (
            total_attempts - total_exact
        ),

        "first_failed_hour": failed_hour,

        "execution_time": perf_counter() - start
    }

    return summary, hourly_records


# ==================================================
# Evaluate all scenarios
# ==================================================

def evaluate_all(
    environments,
    encoder,
    agent,
    episode,
    variant
):

    records = []
    hourly_records = []

    print(
        f"\n=== GREEDY EVALUATION | "
        f"{variant} | Episode {episode} ==="
    )

    for name, env in environments.items():

        result, hourly = evaluate_agent(
            env,
            encoder,
            agent
        )

        records.append({
            "variant": variant,
            "reward_variant": env.reward_variant,
            "episode": episode,
            "scenario": name,
            **result
        })

        for row in hourly:

            hourly_records.append({
                "variant": variant,
                "episode": episode,
                "scenario": name,
                **row
            })

        if variant == "combined" and PREVENT_REVISITS:

            assert result["repeated_attempts"] == 0

        print(
            f"{name} | "
            f"Hours: {result['completed_hours']}/{len(env.hourly_demands)} | "
            f"Target: {result['target_hours']}/{len(env.hourly_demands)} | "
            f"Coverage: {result['weighted_coverage']:.2%} | "
            f"Fallback: {result['fallback_hours']} | "
            f"Exact: {result['exact_evaluations']} | "
            f"Repeated: {result['repeated_attempts']}",
            flush=True
        )

    summary = {
        "variant": variant,
        "reward_variant": records[0]["reward_variant"],

        "episode": episode,

        "total_completed_hours": sum(
            row["completed_hours"]
            for row in records
        ),

        "total_target_hours": sum(
            row["target_hours"]
            for row in records
        ),

        "worst_completed_hours": min(
            row["completed_hours"]
            for row in records
        ),

        "worst_target_hours": min(
            row["target_hours"]
            for row in records
        ),

        "average_daily_coverage": sum(
            row["weighted_coverage"]
            for row in records
        ) / len(records),

        "worst_daily_coverage": min(
            row["weighted_coverage"]
            for row in records
        ),

        "total_fallback_hours": sum(
            row["fallback_hours"]
            for row in records
        ),

        "average_reward": sum(
            row["reward"]
            for row in records
        ) / len(records),

        "total_exact_evaluations": sum(
            row["exact_evaluations"]
            for row in records
        ),

        "total_repeated_attempts": sum(
            row["repeated_attempts"]
            for row in records
        )
    }

    print("\n=== SUMMARY ===")

    print(
        "Completed hours:",
        summary["total_completed_hours"],
        f"/ {sum(len(e.hourly_demands) for e in environments.values())}"
    )

    print(
        "Target hours:",
        summary["total_target_hours"],
        f"/ {sum(len(e.hourly_demands) for e in environments.values())}"
    )

    print(
        f"Average coverage: "
        f"{summary['average_daily_coverage']:.2%}"
    )

    print(
        f"Worst coverage: "
        f"{summary['worst_daily_coverage']:.2%}"
    )

    print(
        "Fallback hours:",
        summary["total_fallback_hours"]
    )

    print(
        "Exact evaluations:",
        summary["total_exact_evaluations"]
    )

    print(
        "Repeated attempts:",
        summary["total_repeated_attempts"]
    )

    return summary, records, hourly_records


# ==================================================
# Test existing model without training
# ==================================================
