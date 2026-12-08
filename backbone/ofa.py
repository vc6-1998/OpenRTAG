import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class OFA(nn.Module):
    """
    A backbone-oriented OFA adaptation.

    We keep a unified feature-space perspective:
    - `ofa_x` is a precomputed prompt-style semantic feature
    - a graph branch captures neighborhood structure
    - a fusion block aligns both modalities for downstream prediction

    This omits the full foundation-model training pipeline.
    """

    def __init__(self, feat_dim, ofa_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        self.semantic_encoder = nn.Sequential(
            nn.Linear(ofa_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.graph_layers = nn.ModuleList()
        self.graph_layers.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.graph_layers.append(SAGEConv(hidden_dim, hidden_dim))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, ofa_x, edge_index):
        graph_hidden = x
        for layer in self.graph_layers:
            graph_hidden = layer(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_encoder(ofa_x)
        interaction = graph_hidden * semantic_hidden
        fusion_input = torch.cat([graph_hidden, semantic_hidden, interaction], dim=1)
        fused = self.fusion_mlp(fusion_input)

        gate = torch.sigmoid(self.gate(torch.cat([graph_hidden, semantic_hidden], dim=1)))
        hidden = semantic_hidden + gate * fused + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
