from config import OD_SCALE, TIME_SCALE, FREQ_SCALE, MIN_STOPS, MAX_FLEET, EVALUATION_BUDGET, HOURS_PER_DAY

import math
import torch

NODE_FEATURE_SIZE = 4
PAIR_FEATURE_SIZE = 3
GLOBAL_FEATURE_SIZE = 13


class GraphStateEncoder:

    def __init__(
        self,
        graph,
        max_stops,
        min_stops=MIN_STOPS,
        max_fleet=MAX_FLEET,
        evaluation_budget=EVALUATION_BUDGET
    ):

        self.graph = graph

        self.nodes = tuple(sorted(graph.nodes))

        self.num_nodes = len(self.nodes)

        self.node_to_idx = {
            node: index
            for index, node in enumerate(self.nodes)
        }

        self.max_stops = max_stops
        self.min_stops = min_stops
        self.max_fleet = max_fleet

        self.evaluation_budget = evaluation_budget

        self.road_adjacency = torch.zeros(
            (self.num_nodes, self.num_nodes),
            dtype=torch.float32
        )

        self.road_time = torch.zeros(
            (self.num_nodes, self.num_nodes),
            dtype=torch.float32
        )

        self.encode_road_network()

    def encode_road_network(self):

        for u, v, data in self.graph.edges(data=True):

            i = self.node_to_idx[u]
            j = self.node_to_idx[v]

            travel_time = (
                data["travel_time"] / TIME_SCALE
            )

            self.road_adjacency[i, j] = 1.0
            self.road_time[i, j] = travel_time

            if not self.graph.is_directed():

                self.road_adjacency[j, i] = 1.0
                self.road_time[j, i] = travel_time

    def encode_demand(self, demand):

        demand_matrix = torch.zeros(
            (self.num_nodes, self.num_nodes),
            dtype=torch.float32
        )

        for (origin, destination), passengers in demand.items():

            i = self.node_to_idx[origin]

            j = self.node_to_idx[destination]

            demand_matrix[i, j] = (
                passengers / OD_SCALE
            )

        return demand_matrix

    def encode_node_features(self, demand_matrix):

        denominator = max(self.num_nodes - 1, 1)

        outgoing_demand = (
            demand_matrix.sum(dim=1) / denominator
        )

        incoming_demand = (
            demand_matrix.sum(dim=0) / denominator
        )

        out_degree = (
            self.road_adjacency.sum(dim=1)
            / denominator
        )

        in_degree = (
            self.road_adjacency.sum(dim=0)
            / denominator
        )

        return torch.stack(
            [
                outgoing_demand,
                incoming_demand,
                out_degree,
                in_degree
            ],
            dim=1
        )

    def encode_pair_features(self, demand_matrix):

        return torch.stack(
            [
                demand_matrix,
                self.road_adjacency,
                self.road_time
            ],
            dim=-1
        )

    def encode_routes(self, routes):

        if routes is None:
            return ()

        return tuple(

            torch.tensor(
                [
                    self.node_to_idx[stop]
                    for stop in route
                ],
                dtype=torch.long
            )

            for route in routes
        )

    def encode_frequencies(
        self,
        frequencies,
        num_routes
    ):

        return torch.tensor(
            [
                frequencies.get(route_id, 0.0)
                / FREQ_SCALE

                for route_id in range(
                    1, num_routes + 1
                )
            ],
            dtype=torch.float32
        )

    def encode_global_features(self, state):

        angle = (
            2 * math.pi * state["hour"] / HOURS_PER_DAY
        )

        best_exists = (
            state["best_routes"] is not None
        )

        best_reward = (
            state["best_reward"]
            if best_exists
            else 0.0
        )

        return torch.tensor(
            [
                math.sin(angle),

                math.cos(angle),

                state["fleet"] / self.max_fleet,

                state["coverage"],

                float(state["feasible"]),

                float(best_exists),

                best_reward,

                state["remaining_budget"]
                / self.evaluation_budget,

                state["edits_used"]
                / self.evaluation_budget,

                state["initial_score"],

                state["potential"],

                self.min_stops / self.num_nodes,

                self.max_stops / self.num_nodes
            ],
            dtype=torch.float32
        )

    def encode_state(self, state):

        demand_matrix = self.encode_demand(
            state["demand"]
        )

        num_routes = len(state["routes"])

        return {

            "node_features":
                self.encode_node_features(
                    demand_matrix
                ),

            "pair_features":
                self.encode_pair_features(
                    demand_matrix
                ),

            "candidate_routes":
                self.encode_routes(
                    state["routes"]
                ),

            "committed_routes":
                self.encode_routes(
                    state["committed_routes"]
                ),

            "best_routes":
                self.encode_routes(
                    state["best_routes"]
                ),

            "candidate_frequencies":
                self.encode_frequencies(
                    state["candidate_frequencies"],
                    num_routes
                ),

            "committed_frequencies":
                self.encode_frequencies(
                    state["frequencies"],
                    len(state["committed_routes"])
                ),

            "global_features":
                self.encode_global_features(state),

            "node_ids": self.nodes
        }
