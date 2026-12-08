import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GNNLLMEnhanced(nn.Module):
    def __init__(self, feat_dim, hidden_dim, llm_hidden_dim, output_dim, dropout, num_layers=2, task_level='node'):
        super(GNNLLMEnhanced, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.convs.append(SAGEConv(hidden_dim, llm_hidden_dim))
        
        self.transformer = nn.TransformerEncoderLayer(d_model=llm_hidden_dim, nhead=4)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer, num_layers=2)

        self.output_layer = nn.Linear(llm_hidden_dim, output_dim)
        self.dropout = dropout
        self.task_level = task_level

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        
        x = x.unsqueeze(1)  
        x = self.transformer_encoder(x)
        x = x.squeeze(1)  
        
        x = self.output_layer(x)
        if self.task_level == 'node':
            x = F.log_softmax(x, dim=1)
        
        return x