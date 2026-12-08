import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphGPT(nn.Module):
    """
    A backbone-oriented GraphGPT adaptation.

    We preserve a lightweight projector intuition:
    - `graphgpt_x` is a precomputed graph-instruction semantic feature
    - a graph encoder models structural context
    - a projection-style fusion aligns graph and semantic spaces
    """

    def __init__(self, feat_dim, graphgpt_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        self.semantic_encoder = nn.Sequential(
            nn.Linear(graphgpt_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.graph_layers = nn.ModuleList()
        self.graph_layers.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.graph_layers.append(SAGEConv(hidden_dim, hidden_dim))

        self.projector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.alignment_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, graphgpt_x, edge_index):
        graph_hidden = x
        for layer in self.graph_layers:
            graph_hidden = layer(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_encoder(graphgpt_x)
        stacked = torch.cat([semantic_hidden, graph_hidden], dim=1)
        projected = self.projector(stacked)
        gate = torch.sigmoid(self.alignment_gate(stacked))

        hidden = semantic_hidden + gate * projected + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
