from config import STATE_EMBEDDING_SIZE, Q_HIDDEN_SIZE_1, Q_HIDDEN_SIZE_2

import torch
import torch.nn as nn

from transit_rl.encoding import (
    GLOBAL_FEATURE_SIZE
)

from transit_rl.models.graph import (
    GraphNetwork,
    EMBEDDING_SIZE
)

from transit_rl.models.routes import (
    RouteEncoder,
    ROUTE_EMBEDDING_SIZE
)

from transit_rl.models.actions import (
    ActionEncoder,
    ACTION_EMBEDDING_SIZE
)


STATE_INPUT_SIZE = (
    EMBEDDING_SIZE
    + 3 * ROUTE_EMBEDDING_SIZE
    + GLOBAL_FEATURE_SIZE
)

class DynamicQNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.gnn = GraphNetwork()

        self.route_encoder = RouteEncoder()

        self.action_encoder = ActionEncoder()

        self.state_network = nn.Sequential(

            nn.Linear(
                STATE_INPUT_SIZE,
                STATE_EMBEDDING_SIZE
            ),

            nn.ReLU(),

            nn.Linear(
                STATE_EMBEDDING_SIZE,
                STATE_EMBEDDING_SIZE
            ),

            nn.ReLU()
        )

        self.q_network = nn.Sequential(

            nn.Linear(
                STATE_EMBEDDING_SIZE
                + ACTION_EMBEDDING_SIZE,
                Q_HIDDEN_SIZE_1
            ),

            nn.ReLU(),

            nn.Linear(Q_HIDDEN_SIZE_1, Q_HIDDEN_SIZE_2),

            nn.ReLU(),

            nn.Linear(Q_HIDDEN_SIZE_2, 1)
        )

    def encode_states(self, states):
        node_features = torch.stack([state["node_features"] for state in states])
        pair_features = torch.stack([state["pair_features"] for state in states])
        node_embeddings, graph_embeddings = self.gnn(node_features, pair_features)

        route_groups = []
        frequencies = []
        for state in states:
            for kind in ("candidate", "committed", "best"):
                route_groups.append(tuple(
                    tuple(route.tolist()) for route in state[f"{kind}_routes"]
                ))
                frequencies.append(None if kind == "best" else state[f"{kind}_frequencies"])

        owners = torch.arange(len(states), device=node_embeddings.device).repeat_interleave(3)
        route_embeddings, plan_embeddings = self.route_encoder(
            node_embeddings, pair_features, route_groups, frequencies, owners
        )
        global_features = torch.stack([state["global_features"] for state in states])
        state_features = torch.cat((
            graph_embeddings, plan_embeddings.reshape(len(states), -1), global_features
        ), dim=1)
        return (
            node_embeddings, pair_features, route_groups[::3],
            route_embeddings[::3], self.state_network(state_features),
        )

    def forward_batch(self, states, actions):
        """Score each state's actions and return Q-values in the original order."""
        action_counts = [len(group) for group in actions]
        if not any(action_counts):
            return tuple(state["node_features"].new_zeros((0,)) for state in states)
        if any(state["node_features"].shape != states[0]["node_features"].shape
               for state in states[1:]):
            return tuple(self(state, group) for state, group in zip(states, actions))

        nodes, pairs, routes, route_embeddings, state_embeddings = self.encode_states(states)
        action_embeddings, owners = self.action_encoder(
            nodes, pairs, routes, route_embeddings, [state["node_ids"] for state in states], actions
        )
        combined = torch.cat((state_embeddings[owners], action_embeddings), dim=1)
        return self.q_network(combined).squeeze(-1).split(action_counts)

    def forward(self, encoded_state, actions):
        return self.forward_batch((encoded_state,), (actions,))[0]
