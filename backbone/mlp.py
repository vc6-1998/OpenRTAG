import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5, use_bn=False, output_head='sigmoid'):
        """
        通用 MLP 模块
        :param output_head: 'sigmoid' (用于边预测/分类), 'softmax', 或 None (用于特征提取/LangGSL)
        """
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        self.use_bn = use_bn
        self.output_head = output_head

        if num_layers == 1:
            self.layers.append(nn.Linear(input_dim, output_dim))
        else:
            # Input Layer
            self.layers.append(nn.Linear(input_dim, hidden_dim))
            if use_bn: self.bns.append(nn.BatchNorm1d(hidden_dim))
            
            # Hidden Layers
            for _ in range(num_layers - 2):
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn: self.bns.append(nn.BatchNorm1d(hidden_dim))
            
            # Output Layer
            self.layers.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        # Hidden Layers
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            if self.use_bn and len(self.bns) > i:
                x = self.bns[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Output Layer
        x = self.layers[-1](x)
        
        # Output Head (Activation)
        if self.output_head == 'sigmoid':
            x = torch.sigmoid(x)
        elif self.output_head == 'softmax':
            x = F.softmax(x, dim=1)
        # 如果是 None，就直接输出 Logits/Embedding (LangGSL 需要这个)
        
        return x