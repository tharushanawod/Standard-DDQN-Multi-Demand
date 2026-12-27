from config import ACTION_EMBEDDING_SIZE, ACTION_HIDDEN_SIZE

import torch
import torch.nn as nn

from torch.nn.utils.rnn import pad_sequence

from transit_rl.models.graph import EMBEDDING_SIZE
from transit_rl.models.routes import ROUTE_EMBEDDING_SIZE, encode_paths


ACTION_TYPES = (
    "FINISH_HOUR",
    "EXTEND_START",
    "EXTEND_END",
    "SHORTEN_START",
    "SHORTEN_END"
)

NUM_ACTION_TYPES = len(ACTION_TYPES)

class ActionEncoder(nn.Module):

    def __init__(
        self,
        node_embedding_size=EMBEDDING_SIZE,
        route_embedding_size=ROUTE_EMBEDDING_SIZE,
        action_embedding_size=ACTION_EMBEDDING_SIZE
    ):

        super().__init__()

        self.path_encoder = nn.GRU(
            input_size=node_embedding_size,
            hidden_size=action_embedding_size,
            batch_first=True
        )

        input_size = (
            NUM_ACTION_TYPES
            + route_embedding_size
            + action_embedding_size
            + 3
        )

        self.action_network = nn.Sequential(

            nn.Linear(input_size, ACTION_HIDDEN_SIZE),

            nn.ReLU(),

            nn.Linear(ACTION_HIDDEN_SIZE, action_embedding_size)
        )

    @staticmethod
    def get_affected_path(operation, route, payload, node_to_idx):
        if operation.startswith("EXTEND"):
            segment = tuple(node_to_idx[stop] for stop in payload)
            endpoint = route[0] if operation == "EXTEND_START" else route[-1]
            return (endpoint, *segment), len(segment), len(route) + len(segment)
        if operation == "SHORTEN_START":
            return route[:payload + 1][::-1], payload, len(route) - payload
        if operation == "SHORTEN_END":
            return route[-(payload + 1):], payload, len(route) - payload
        raise ValueError(f"Unknown operation: {operation}")

    def forward(self, node_embeddings, pair_features, routes, route_embeddings, node_ids, actions):
        """Flatten actions across states and retain their owning state indices."""
        owners, operations, route_ids, paths, path_sizes = [], [], [], [], []
        for owner, (state_routes, stop_ids, state_actions) in enumerate(zip(routes, node_ids, actions)):
            node_to_idx = {stop: index for index, stop in enumerate(stop_ids)}
            for operation, route_id, payload in state_actions:
                owners.append(owner)
                operations.append(ACTION_TYPES.index(operation))
                if operation == "FINISH_HOUR":
                    route_ids.append(0)
                    paths.append((0,))
                    path_sizes.append((0, 0))
                else:
                    path, changed, new_length = self.get_affected_path(
                        operation, state_routes[route_id - 1], payload, node_to_idx
                    )
                    route_ids.append(route_id)
                    paths.append(path)
                    path_sizes.append((changed, new_length))

        device = node_embeddings.device
        owner_ids = torch.tensor(owners, device=device)
        operation_ids = torch.tensor(operations, device=device)
        edit_mask = operation_ids.ne(0)
        paths_encoded, travel_times = encode_paths(
            self.path_encoder, node_embeddings, pair_features, owner_ids, paths
        )
        # Route ID zero contributes no route or path features for FINISH_HOUR.
        padded_routes = pad_sequence(route_embeddings, batch_first=True)
        empty_route = padded_routes.new_zeros((len(routes), 1, padded_routes.shape[-1]))
        padded_routes = torch.cat((empty_route, padded_routes), dim=1)
        selected_routes = padded_routes[owner_ids, torch.tensor(route_ids, device=device)]
        operation_features = nn.functional.one_hot(operation_ids, NUM_ACTION_TYPES).to(node_embeddings)
        size_features = node_embeddings.new_tensor(path_sizes) / node_embeddings.shape[1]
        action_features = torch.cat((
            operation_features,
            selected_routes,
            paths_encoded * edit_mask[:, None],
            size_features,
            travel_times[:, None],
        ), dim=1)
        return self.action_network(action_features), owner_ids
