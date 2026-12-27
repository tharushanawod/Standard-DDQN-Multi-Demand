def route_key(route):

    route = tuple(route)

    return min(route, route[::-1])


def has_duplicate_routes(state):

    keys = [
        route_key(route)
        for route in state
        if len(route) >= 2
    ]

    return len(keys) != len(set(keys))


from config import MIN_STOPS

import networkx as nx


FINISH_HOUR = ("FINISH_HOUR", None, None)

def generate_extensions(
    graph,
    route,
    endpoint,
    max_stops
):

    remaining_space = max_stops - len(route)

    if remaining_space <= 0:
        return []

    blocked_nodes = set(route) - {endpoint}

    allowed_nodes = (
        set(graph.nodes) - blocked_nodes
    )

    subgraph = graph.subgraph(allowed_nodes)

    shortest_paths = nx.single_source_dijkstra_path(
        subgraph,
        endpoint,
        weight="travel_time"
    )

    extensions = set()

    # Preserve single-stop extensions

    for neighbor in subgraph.neighbors(endpoint):

        extensions.add((neighbor,))

    # Generate multi-stop extensions

    for path in shortest_paths.values():

        segment = tuple(path[1:])

        if 1 <= len(segment) <= remaining_space:

            extensions.add(segment)

    return sorted(extensions)

def generate_edit_candidates(
    graph,
    routes,
    max_stops,
    min_stops=MIN_STOPS
):

    candidates = {}

    routes = tuple(
        tuple(route) for route in routes
    )

    def add_candidate(
        operation,
        route_index,
        payload,
        new_route
    ):

        if not min_stops <= len(new_route) <= max_stops:
            return

        if len(new_route) != len(set(new_route)):
            return

        candidate = (
            routes[:route_index]
            + (new_route,)
            + routes[route_index + 1:]
        )

        if has_duplicate_routes(candidate):
            return

        action = (
            operation,
            route_index + 1,
            payload
        )

        candidates[action] = candidate

    for index, route in enumerate(routes):

        # EXTEND_START

        start_extensions = generate_extensions(
            graph,
            route,
            route[0],
            max_stops
        )

        for segment in start_extensions:

            new_route = segment[::-1] + route

            add_candidate(
                "EXTEND_START",
                index,
                segment,
                new_route
            )

        # EXTEND_END

        end_extensions = generate_extensions(
            graph,
            route,
            route[-1],
            max_stops
        )

        for segment in end_extensions:

            new_route = route + segment

            add_candidate(
                "EXTEND_END",
                index,
                segment,
                new_route
            )

        # SHORTEN_START and SHORTEN_END

        max_removals = len(route) - min_stops

        for count in range(1, max_removals + 1):

            add_candidate(
                "SHORTEN_START",
                index,
                count,
                route[count:]
            )

            add_candidate(
                "SHORTEN_END",
                index,
                count,
                route[:-count]
            )

    return candidates
