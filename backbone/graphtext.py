import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphText(nn.Module):
    """
    A backbone-oriented GraphText adaptation.

    We keep the text-space reasoning intuition:
    - `graphtext_x` is a precomputed structured prompt embedding
    - a graph branch provides local structural correction
    - a scope gate controls the influence of graph correction
    """

    def __init__(self, feat_dim, graphtext_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        self.semantic_encoder = nn.Sequential(
            nn.Linear(graphtext_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.graph_layers = nn.ModuleList()
        self.graph_layers.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.graph_layers.append(SAGEConv(hidden_dim, hidden_dim))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scope_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, graphtext_x, edge_index):
        graph_hidden = x
        for layer in self.graph_layers:
            graph_hidden = layer(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_encoder(graphtext_x)
        stacked = torch.cat([semantic_hidden, graph_hidden], dim=1)
        fused = self.fusion_mlp(stacked)
        gate = torch.sigmoid(self.scope_gate(stacked))

        hidden = semantic_hidden + gate * fused + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
