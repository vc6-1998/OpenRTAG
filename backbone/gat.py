import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, num_heads, dropout, task_level="node"):
        super(GAT, self).__init__()
        self.adj = None
        self.query_edges = None

        self.gat1 = GATConv(feat_dim, hidden_dim, num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * num_heads, output_dim, 1, dropout=dropout)
        self.relu = nn.ReLU()
        if task_level != "node":
            self.fc2_node_edge = nn.Linear(output_dim * 2, output_dim)

    def forward(self, feature, adj, query_edges=None, return_embedding=False):
        hidden = self.gat1(feature, adj)
        hidden = self.relu(hidden)
        if query_edges is None:
            output = self.gat2(hidden, adj)
            if return_embedding:
                return output, hidden
        else:
            node_repr = self.gat2(hidden, adj)
            edge_repr = torch.cat((node_repr[self.query_edges[:, 0]], node_repr[self.query_edges[:, 1]]), dim=-1)
            output = self.fc2_node_edge(edge_repr)
            if return_embedding:
                return output, node_repr

        return output
