import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class HybridLLMGNN(nn.Module):
    def __init__(self, feat_dim, llm_feat_dim, hidden_dim, output_dim, num_heads, dropout, task_level="node"):
        super(HybridLLMGNN, self).__init__()
        self.adj = None
        self.query_edges = None
        
        self.gnn1 = GATConv(feat_dim, hidden_dim, num_heads, dropout=dropout)
        self.gnn2 = GATConv(hidden_dim*num_heads, hidden_dim, 1, dropout=dropout)
        
        self.llm_proj = nn.Linear(llm_feat_dim, hidden_dim)
        
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        
        if task_level != "node":
            self.fc2_node_edge = nn.Linear(output_dim * 2, output_dim)

    def forward(self, feature, llm_feature, adj, query_edges=None):
        gnn_x = self.gnn1(feature, adj)
        gnn_x = self.relu(gnn_x)
        gnn_x = self.gnn2(gnn_x, adj)
        
        llm_x = self.llm_proj(llm_feature)
        llm_x = self.relu(llm_x)
        
        gnn_x = gnn_x.unsqueeze(1)
        llm_x = llm_x.unsqueeze(1)
        attn_output, _ = self.attention(gnn_x, llm_x, llm_x)
        attn_output = attn_output.squeeze(1)
        
        fused_x = torch.cat([gnn_x.squeeze(1), attn_output], dim=1)
        fused_x = self.fusion(fused_x)
        fused_x = self.relu(fused_x)
        
        x = self.output_layer(fused_x)
        
        if query_edges is None:
            output = x
        else:
            x = torch.cat((x[query_edges[:, 0]], x[query_edges[:, 1]]), dim=-1)
            output = self.fc2_node_edge(x)
        
        return output