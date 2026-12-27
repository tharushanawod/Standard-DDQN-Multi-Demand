from config import EMBEDDING_SIZE, NUM_GNN_LAYERS

import torch
import torch.nn as nn

from transit_rl.encoding import (
    NODE_FEATURE_SIZE,
    PAIR_FEATURE_SIZE
)


class MessagePassingLayer(nn.Module):

    def __init__(
        self,
        embedding_size,
        pair_feature_size
    ):

        super().__init__()

        self.message_network = nn.Sequential(

            nn.Linear(
                2 * embedding_size
                + 2 * pair_feature_size,
                embedding_size
            ),

            nn.ReLU(),

            nn.Linear(
                embedding_size,
                embedding_size
            )
        )

        self.attention_network = nn.Linear(
            embedding_size,
            1
        )

        self.update_network = nn.Sequential(

            nn.Linear(
                2 * embedding_size,
                embedding_size
            ),

            nn.ReLU()
        )

        self.normalization = nn.LayerNorm(
            embedding_size
        )

    def forward(
        self,
        node_embeddings,
        pair_features
    ):

        num_nodes = node_embeddings.shape[-2]
        pair_shape = (*node_embeddings.shape[:-2], num_nodes, num_nodes, -1)
        source = node_embeddings.unsqueeze(-2).expand(pair_shape)
        target = node_embeddings.unsqueeze(-3).expand(pair_shape)

        message_input = torch.cat(
            [
                source,
                target,
                pair_features,
                pair_features.transpose(-3, -2)
            ],
            dim=-1
        )

        messages = self.message_network(
            message_input
        )

        attention_scores = self.attention_network(
            messages
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=-2
        )

        aggregated_messages = (
            messages * attention_weights
        ).sum(dim=-2)

        updated_embeddings = self.update_network(
            torch.cat(
                [
                    node_embeddings,
                    aggregated_messages
                ],
                dim=-1
            )
        )

        return self.normalization(
            node_embeddings + updated_embeddings
        )

class GraphNetwork(nn.Module):

    def __init__(
        self,
        node_feature_size=NODE_FEATURE_SIZE,
        pair_feature_size=PAIR_FEATURE_SIZE,
        embedding_size=EMBEDDING_SIZE,
        num_layers=NUM_GNN_LAYERS
    ):

        super().__init__()

        self.node_encoder = nn.Sequential(

            nn.Linear(
                node_feature_size,
                embedding_size
            ),

            nn.ReLU()
        )

        self.layers = nn.ModuleList([

            MessagePassingLayer(
                embedding_size,
                pair_feature_size
            )

            for _ in range(num_layers)
        ])

    def forward(
        self,
        node_features,
        pair_features
    ):

        node_embeddings = self.node_encoder(
            node_features
        )

        for layer in self.layers:

            node_embeddings = layer(
                node_embeddings,
                pair_features
            )

        graph_embedding = node_embeddings.mean(
            dim=-2
        )

        return node_embeddings, graph_embedding
