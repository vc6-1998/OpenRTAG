import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GIANT(nn.Module):
    """
    A backbone-oriented GIANT adaptation.

    We keep the downstream fusion module only:
    - a precomputed GIANT feature acts as graph-aware semantic input
    - a graph branch learns task-specific structural refinement
    - a residual gate preserves the graph-aware semantic bias

    The expensive neighborhood-prediction / XR-Transformer stage is replaced
    by an offline preprocess that prepares `giant_x` ahead of time.
    """

    def __init__(self, feat_dim, giant_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super(GIANT, self).__init__()
        self.semantic_proj = nn.Sequential(
            nn.Linear(giant_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, giant_x, edge_index):
        graph_hidden = x
        for conv in self.convs:
            graph_hidden = conv(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_proj(giant_x)
        stacked = torch.cat([graph_hidden, semantic_hidden], dim=1)
        gate = torch.sigmoid(self.gate(stacked))
        fused = self.fusion_mlp(stacked)

        hidden = semantic_hidden + gate * fused + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
