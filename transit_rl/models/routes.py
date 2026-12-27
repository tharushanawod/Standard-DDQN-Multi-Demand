from config import ROUTE_EMBEDDING_SIZE

import torch
import torch.nn as nn

from transit_rl.models.graph import EMBEDDING_SIZE


def encode_paths(gru, node_embeddings, pair_features, owners, paths):
    """Encode variable-length paths and sum the travel times of real links."""
    max_length = max(map(len, paths))
    device = node_embeddings.device
    lengths = torch.tensor([len(path) for path in paths], device=device)
    indices = torch.tensor(
        [list(path) + [0] * (max_length - len(path)) for path in paths],
        device=device,
    )
    outputs, _ = gru(node_embeddings[owners[:, None], indices])
    path_embeddings = outputs[torch.arange(len(paths), device=device), lengths - 1]

    edge_times = pair_features[owners[:, None], indices[:, :-1], indices[:, 1:], 2]
    real_edges = torch.arange(max_length - 1, device=device) < lengths[:, None] - 1
    travel_times = edge_times.masked_fill(~real_edges, 0).sum(dim=1)
    return path_embeddings, travel_times


class RouteEncoder(nn.Module):

    def __init__(
        self,
        node_embedding_size=EMBEDDING_SIZE,
        route_embedding_size=ROUTE_EMBEDDING_SIZE
    ):

        super().__init__()

        self.route_embedding_size = route_embedding_size

        self.gru = nn.GRU(
            input_size=node_embedding_size,
            hidden_size=route_embedding_size,
            batch_first=True
        )

        self.route_network = nn.Sequential(

            nn.Linear(
                route_embedding_size + 4,
                route_embedding_size
            ),

            nn.ReLU(),

            nn.Linear(
                route_embedding_size,
                route_embedding_size
            )
        )

    def forward(self, node_embeddings, pair_features, route_groups, frequencies, owners):
        """Encode all routes together, then pool each plan separately."""
        device = node_embeddings.device
        group_sizes = [len(routes) for routes in route_groups]
        paths = [route for routes in route_groups for route in routes]
        if not paths:
            return (
                tuple(node_embeddings.new_zeros((0, self.route_embedding_size)) for _ in route_groups),
                node_embeddings.new_zeros((len(route_groups), self.route_embedding_size)),
            )

        group_ids = torch.tensor(
            [index for index, size in enumerate(group_sizes) for _ in range(size)],
            device=device,
        )
        route_embeddings, travel_times = encode_paths(
            self.gru, node_embeddings, pair_features, owners[group_ids], paths
        )

        frequency_values = torch.cat([
            node_embeddings.new_zeros(size) if values is None else values.to(node_embeddings)
            for size, values in zip(group_sizes, frequencies)
        ])
        frequency_known = node_embeddings.new_tensor([
            float(values is not None) for size, values in zip(group_sizes, frequencies)
            for _ in range(size)
        ])
        route_lengths = node_embeddings.new_tensor([len(path) for path in paths])
        route_lengths = route_lengths / node_embeddings.shape[1]
        extra_features = torch.stack(
            (frequency_values, route_lengths, travel_times, frequency_known), dim=1
        )
        embeddings = self.route_network(torch.cat((route_embeddings, extra_features), dim=1))

        sums = embeddings.new_zeros((len(route_groups), self.route_embedding_size))
        sums.index_add_(0, group_ids, embeddings)
        counts = embeddings.new_tensor(group_sizes).clamp_min(1)
        return embeddings.split(group_sizes), sums / counts[:, None]
