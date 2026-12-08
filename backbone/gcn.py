import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import issparse

class GCNLayer(nn.Module):

    def __init__(self, in_feats, out_feats):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_feats, out_feats)

    def reset_parameters(self):
        self.linear.reset_parameters()

    def forward(self, x, adj):
        # GCN: H = ReLU(AXW)
        h = torch.mm(adj, x)
        h = self.linear(h)
        return h


class GCN(nn.Module):

    def __init__(self, in_feats, hidden_feats, num_classes, dropout_rate=0.5):
        super(GCN, self).__init__()
        self.gcn1 = GCNLayer(in_feats, hidden_feats)
        self.gcn2 = GCNLayer(hidden_feats, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

    def reset_parameters(self):
        self.gcn1.reset_parameters()
        self.gcn2.reset_parameters()

    def forward(self, x, adj, return_embedding=False):
        hidden = self.gcn1(x, adj)
        hidden = F.relu(hidden)
        hidden = self.dropout(hidden)
        logits = self.gcn2(hidden, adj)
        if return_embedding:
            return logits, hidden
        return logits

    def preprocess(self, adj, feature):
        """ 归一化邻接矩阵并缓存，供 model_forward 使用 """
        import scipy.sparse as sp
        device = next(self.parameters()).device

        if not torch.is_tensor(feature):
            feature = torch.tensor(feature).float()
        self.cached_x = feature.to(device)

        if issparse(adj):
            adj = adj + sp.eye(adj.shape[0])

            rowsum = np.array(adj.sum(1))
            d_inv_sqrt = np.power(rowsum, -0.5).flatten()
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.

            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            adj_normalized = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)

            coo = adj_normalized.tocoo().astype(np.float32)
            indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
            values = torch.from_numpy(coo.data)
            shape = torch.Size(coo.shape)
            adj_tensor = torch.sparse.FloatTensor(indices, values, shape)
        else:
            adj_tensor = adj

        self.cached_adj = adj_tensor.to(device)

    def model_forward(self, data, device):
        """ 无参前向传播，使用缓存数据 """
        if self.cached_adj is None:
            raise RuntimeError("Call preprocess() before model_forward()")
        return self.forward(self.cached_x, self.cached_adj)
