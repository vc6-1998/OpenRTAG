import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class LLMGNNEnhanced(nn.Module):
    def __init__(self, feat_dim, llm_feat_dim, hidden_dim, output_dim, num_heads, dropout, task_level="node"):
        super(LLMGNNEnhanced, self).__init__()
        self.adj = None
        self.query_edges = None
        
        self.fusion = nn.Linear(feat_dim + llm_feat_dim, feat_dim)
        
        self.gat1 = GATConv(feat_dim, hidden_dim, num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim*num_heads, output_dim, 1, dropout=dropout)
        self.relu = nn.ReLU()
        
        if task_level != "node":
            self.fc2_node_edge = nn.Linear(output_dim * 2, output_dim)

    def forward(self, feature, llm_feature, adj, query_edges=None):
        fused_feature = self.fusion(torch.cat([feature, llm_feature], dim=1))
        fused_feature = self.relu(fused_feature)
        
        x = self.gat1(fused_feature, adj)
        x = self.relu(x)
        
        if query_edges is None:
            output = self.gat2(x, adj)
        else:
            x = self.gat2(x, adj)
            x = torch.cat((x[query_edges[:, 0]], x[query_edges[:, 1]]), dim=-1)
            output = self.fc2_node_edge(x)
        
        return output