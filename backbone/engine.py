import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class ENGINE(nn.Module):
    """
    A backbone-oriented ENGINE adaptation.

    We keep the downstream side-structure tuning intuition:
    - a precomputed semantic feature acts as the frozen LLM-side signal
    - a graph ladder injects structural messages layer by layer
    - a gate controls semantic/graph mixing at each layer

    This omits full LLM tuning and inference-time early exit.
    """

    def __init__(self, feat_dim, engine_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super(ENGINE, self).__init__()
        self.input_proj = nn.Linear(engine_feat_dim, hidden_dim)
        self.graph_input_proj = nn.Linear(feat_dim, hidden_dim)

        self.semantic_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.g_ladders = nn.ModuleList(
            [SAGEConv(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.fusion_gates = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, engine_x, edge_index):
        hidden = self.input_proj(engine_x)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        graph_hidden = self.graph_input_proj(x)
        graph_hidden = F.relu(graph_hidden)

        for semantic_layer, g_ladder, fusion_gate, layer_norm in zip(
            self.semantic_layers, self.g_ladders, self.fusion_gates, self.layer_norms
        ):
            semantic_update = F.relu(semantic_layer(hidden))
            graph_message = F.relu(g_ladder(graph_hidden, edge_index))

            stacked = torch.cat([semantic_update, graph_message], dim=1)
            gate = torch.sigmoid(fusion_gate(stacked))
            mixed = gate * graph_message + (1.0 - gate) * semantic_update

            hidden = layer_norm(hidden + mixed)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            graph_hidden = hidden

        return self.classifier(hidden)
