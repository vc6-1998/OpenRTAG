import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphAdapter(nn.Module):
    """
    A backbone-oriented GraphAdapter adaptation.

    We only keep the downstream structural adapter part:
    - a graph encoder produces structural representations
    - a prompted semantic encoder provides frozen text-side features
    - an MLP fusion block mixes both signals
    - a residual path keeps the original semantic bias

    This is intentionally lighter than the full paper and does not include
    auto-regressive pre-training inside the backbone module.
    """

    def __init__(self, feat_dim, prompt_feat_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        self.semantic_encoder = nn.Sequential(
            nn.Linear(prompt_feat_dim, hidden_dim),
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
        self.adapter_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, prompt_x, edge_index):
        graph_hidden = x
        for layer in self.graph_layers:
            graph_hidden = layer(graph_hidden, edge_index)
            graph_hidden = F.relu(graph_hidden)
            graph_hidden = F.dropout(graph_hidden, p=self.dropout, training=self.training)

        semantic_hidden = self.semantic_encoder(prompt_x)
        stacked = torch.cat([graph_hidden, semantic_hidden], dim=1)
        gate = torch.sigmoid(self.adapter_gate(stacked))
        fused = self.fusion_mlp(stacked)

        # Keep the semantic bias while injecting graph-derived structure.
        hidden = semantic_hidden + gate * fused + (1.0 - gate) * graph_hidden
        hidden = self.layer_norm(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)
