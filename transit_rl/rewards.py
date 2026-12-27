from config import MINUTES_PER_HOUR, W_R3_FLEET, W_R3_OPERATING_TIME
from config import COVERAGE_TARGET, REWARD_VARIANTS, W_COVERAGE_SHORTFALL, W_R2_VIOLATION
from config import T_REF, MAX_FLEET, W_QUALITY, W_OPERATION, W_TRANSITION, INFEASIBLE_REWARD, W_VIOLATION




def route_edges(route):

    return {
        tuple(sorted((u, v)))
        for u, v in zip(route, route[1:])
    }


def calculate_transition_cost(
    previous_routes,
    current_routes
):

    if len(previous_routes) != len(current_routes):
        raise ValueError(
            "Route count must remain fixed."
        )

    total_changes = 0

    for old, new in zip(
        previous_routes,
        current_routes
    ):

        old_edges = route_edges(old)
        new_edges = route_edges(new)

        changes = old_edges ^ new_edges

        total_changes += len(changes)

    return total_changes

def calculate_dynamic_reward(
    previous_routes,
    result
):

    # 1. Service quality

    coverage = result["served_ratio"]
    avg_time = result["travel_time"]["average"]

    if avg_time is None:
        quality = 0.0
    else:
        quality = (
            coverage ** 2
            * T_REF / (T_REF + avg_time)
        )

    # 2. Operational cost

    operation = result["fleet"] / MAX_FLEET

    # 3. Transition cost

    transition = calculate_transition_cost(
        previous_routes,
        result["state"]
    )

    # 4. Final reward

    if not result["feasible"]:

        reward = INFEASIBLE_REWARD

    else:

        reward = (
            W_QUALITY * quality
            - W_OPERATION * operation
            - W_TRANSITION * transition
        )

    # 5. Return all reward components

    return {
        "service_quality": quality,
        "operational_cost": operation,
        "transition_cost": transition,
        "reward": reward
    }


def calculate_fleet_violation(fleet):

    return max(
        0,
        fleet - MAX_FLEET
    ) / MAX_FLEET


def normalized_transition_cost(
    previous_routes,
    current_routes
):

    if len(previous_routes) != len(current_routes):
        raise ValueError("Route count must remain fixed.")

    changes = 0
    total_links = 0

    for old_route, new_route in zip(
        previous_routes,
        current_routes
    ):

        old_edges = route_edges(old_route)
        new_edges = route_edges(new_route)

        changes += len(old_edges ^ new_edges)

        total_links += len(old_edges | new_edges)

    return changes / max(total_links, 1)


def calculate_normalized_reward(
    committed_routes,
    result,
    variant='R0'
):

    components = calculate_dynamic_reward(
        committed_routes,
        result
    )

    raw_transition = components["transition_cost"]

    transition = normalized_transition_cost(
        committed_routes,
        result["state"]
    )

    if variant not in REWARD_VARIANTS:
        raise ValueError(f"Unknown reward variant {variant}")
    shortfall = max(0.0, COVERAGE_TARGET - result["served_ratio"])
    penalty = W_COVERAGE_SHORTFALL * shortfall if variant != "R0" else 0.0
    fleet_cost = components["operational_cost"]
    if variant == "R3":
        time_cost = result["vehicle_minutes"] / (MAX_FLEET * MINUTES_PER_HOUR)
        components["operating_time_cost"] = time_cost
        operation_penalty = W_R3_FLEET * fleet_cost + W_R3_OPERATING_TIME * time_cost
    else:
        operation_penalty = W_OPERATION * fleet_cost
    score = (
        W_QUALITY * components["service_quality"]
        - operation_penalty
        - W_TRANSITION * transition
        - penalty
    )

    reward = score if result["feasible"] else INFEASIBLE_REWARD

    return {
        **components,
        "score": score,
        "coverage_penalty": penalty,
        "transition_links": raw_transition,
        "transition_cost": transition,
        "reward": reward
    }


def calculate_normalized_candidate_score(
    committed_routes,
    result,
    variant='R0'
):

    components = calculate_normalized_reward(committed_routes, result, variant)
    weight = W_R2_VIOLATION if variant == "R2" else W_VIOLATION
    return components["score"] - weight * calculate_fleet_violation(result["fleet"])


def failed_hour(variant, candidates, current):
    """Return terminal base reward and the candidate used for failure diagnostics."""
    if variant != "R2":
        return INFEASIBLE_REWARD, current
    best = min((x for x in candidates if x["converged"]),
               key=lambda x: x["fleet"], default=None)
    # No reliable fleet estimate if the frequency solver never converged.
    if best is None:
        return INFEASIBLE_REWARD - W_R2_VIOLATION, current
    violation = calculate_fleet_violation(best["fleet"])
    return INFEASIBLE_REWARD - W_R2_VIOLATION * violation, best
