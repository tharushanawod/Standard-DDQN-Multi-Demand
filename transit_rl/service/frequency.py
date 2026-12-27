from config import BUS_SEATS, LOAD_FACTOR, MIN_FREQUENCY, MAX_FLEET, FREQUENCY_MAX_ITERATIONS, FREQUENCY_TOLERANCE, FREQUENCY_DAMPING, MINUTES_PER_HOUR, NUMERICAL_EPSILON

import math

from transit_rl.service.assignment import (
    assign_passengers,
    segment_time
)


def calculate_link_loads(state, assignment):

    loads = {}

    # Initialize directional links

    for route_id, route in enumerate(state, 1):

        if len(route) < 2:
            continue

        loads[route_id] = {}

        for u, v in zip(route, route[1:]):

            loads[route_id][(u, v)] = 0.0
            loads[route_id][(v, u)] = 0.0

    # Accumulate passenger loads

    for item in assignment["assignments"]:

        passengers = item["passengers"]

        for route_id, segment in item["legs"]:

            for u, v in zip(segment, segment[1:]):

                loads[route_id][(u, v)] += passengers

    return loads



def calculate_frequencies(
    loads,
    seats=BUS_SEATS,
    load_factor=LOAD_FACTOR,
    min_frequency=MIN_FREQUENCY
):

    frequencies = {}

    capacity = seats * load_factor

    for route_id, route_loads in loads.items():

        maximum_load = max(
            route_loads.values(),
            default=0.0
        )

        required_frequency = maximum_load / capacity

        frequency = max(
            min_frequency,
            required_frequency
        )

        frequencies[route_id] = frequency

    return frequencies


def calculate_fleet(graph, state, frequencies):

    fleet = {}

    for route_id, route in enumerate(state, 1):

        if len(route) < 2:
            continue

        one_way_time = segment_time(
            graph,
            route
        )

        round_trip_time = 2 * one_way_time

        frequency = frequencies[route_id]

        required_vehicles = (
            frequency * round_trip_time / MINUTES_PER_HOUR
        )

        fleet[route_id] = math.ceil(
            required_vehicles - NUMERICAL_EPSILON
        )

    return fleet



def evaluate_service(
    graph,
    state,
    demand,
    max_fleet=MAX_FLEET,
    max_iterations=FREQUENCY_MAX_ITERATIONS,
    tolerance=FREQUENCY_TOLERANCE,
    damping=FREQUENCY_DAMPING
):

    # 1. Initialize route frequencies

    frequencies = {
        i: MIN_FREQUENCY
        for i, route in enumerate(state, 1)
        if len(route) >= 2
    }

    # 2. Repeat assignment and frequency calculation
    path_cache = {}
    for iteration in range(1, max_iterations + 1):

        assignment = assign_passengers(
            graph,
            state,
            demand,
            frequencies,
            path_cache=path_cache
        )

        loads = calculate_link_loads(
            state,
            assignment
        )

        target = calculate_frequencies(loads)

        # 3. Measure the frequency difference

        error = max(
            (
                abs(target[i] - frequencies[i])
                for i in frequencies
            ),
            default=0.0
        )

        # 4. Check convergence

        if error <= tolerance:
            break

        # 5. Gradually update frequencies

        if iteration < max_iterations:

            frequencies = {
                i: (
                    (1 - damping) * frequencies[i]
                    + damping * target[i]
                )
                for i in frequencies
            }

    converged = error <= tolerance

    # 6. Calculate required vehicles

    fleet = calculate_fleet(
        graph,
        state,
        frequencies
    )

    total_fleet = sum(fleet.values())

    # 7. Check fleet feasibility

    feasible = (
        converged
        and total_fleet <= max_fleet
    )

    # 8. Return evaluation results

    return {
        "assignment": assignment,
        "loads": loads,
        "frequencies": frequencies,
        "required_frequencies": target,
        "fleet": fleet,
        "total_fleet": total_fleet,
        "converged": converged,
        "iterations": iteration,
        "error": error,
        "feasible": feasible
    }
