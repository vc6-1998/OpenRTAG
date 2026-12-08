import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class ZeroG(nn.Module):
    """
    A backbone-oriented ZeroG adaptation.

    We keep a light zero-shot style structure:
    - `zerog_x` is a precomputed semantic feature without label supervision
    - a shallow graph branch transfers structure into the semantic space
    - a gate controls the structural transfer intensity
    """

    def __init__(self, feat_dim, zerog_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        self.semantic_encoder = nn.Sequential(
            nn.Linear(zerog_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.graph_layers = nn.ModuleList()
        self.graph_layers.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.graph_layers.append(SAGEConv(hidden_dim, hidden_dim))

        self.transfer_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.transfer_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, zerog_x, edge_index):
        graph_hidden = x
        for layer in self.graph_layers:
            graph_hidden = layer(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_encoder(zerog_x)
        stacked = torch.cat([semantic_hidden, graph_hidden], dim=1)
        transfer = self.transfer_mlp(stacked)
        gate = torch.sigmoid(self.transfer_gate(stacked))

        hidden = semantic_hidden + gate * transfer + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
