import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGE(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, num_layers=2, task_level='node'):
        super(GraphSAGE, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.convs.append(SAGEConv(hidden_dim, output_dim))
        self.dropout = dropout
        self.task_level = task_level

    def forward(self, x, edge_index, return_embedding=False):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        hidden = x
        x = self.convs[-1](x, edge_index)
        if self.task_level == 'node':
            x = F.log_softmax(x, dim=1)
        if return_embedding:
            return x, hidden
        return x
