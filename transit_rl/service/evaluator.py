from transit_rl.service.assignment import segment_time
from transit_rl.service.frequency import evaluate_service
from transit_rl.service.travel_time import calculate_travel_time

def calculate_reward(
    served_passengers,
    total_demand,
    total_travel_time,
    feasible=True
):

    # 1. Check feasibility

    if not feasible:
        return 0.0

    # 2. Prevent division by zero

    if total_demand <= 0:
        return 0.0

    if total_travel_time <= 0:
        return 0.0

    # 3. Calculate served demand ratio

    served_ratio = (
        served_passengers / total_demand
    )

    # 4. Calculate reward - Equation 16

    reward = (
        served_ratio**2 / total_travel_time
    )

    return reward


def evaluate_network(graph, state, demand):

    # 1. Passenger assignment and frequency setting

    service = evaluate_service(
        graph,
        state,
        demand
    )

    # 2. Calculate travel time

    travel = calculate_travel_time(
        graph,
        service["assignment"],
        service["frequencies"]
    )

    # 3. Calculate served and unmet demand

    direct = service["assignment"]["direct"]

    transfer = service["assignment"]["transfer"]

    unmet = service["assignment"]["unmet"]

    served = direct + transfer

    total_demand = sum(demand.values())

    # 4. Calculate reward

    reward = calculate_reward(
        served,
        total_demand,
        travel["total"],
        service["feasible"]
    )

    # 5. Return network performance

    return {
        "state": state,
        "direct": direct,
        "transfer": transfer,
        "unmet": unmet,
        "served": served,
        "served_ratio": (
            served / total_demand
            if total_demand > 0 else 0.0
        ),
        "travel_time": travel,
        "frequencies": service["frequencies"],
        # Round-trip vehicle minutes per hour, before per-route fleet rounding.
        "vehicle_minutes": sum(
            2 * segment_time(graph, route) * service["frequencies"][route_id]
            for route_id, route in enumerate(state, 1) if len(route) >= 2
        ),
        "fleet": service["total_fleet"],
        "feasible": service["feasible"],
        "converged": service["converged"],
        "reward": reward
    }
