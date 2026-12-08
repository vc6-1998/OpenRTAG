import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops

# Benchmark 通用
from backbone.gcn import GCN
from utils.utils import accuracy
from task.node_classification import node_classification_task

# --- TAM 核心工具函数 (移植自 IGL-Bench tam.py) ---

def compute_jsd(dist1, dist2):
    """Jensen-Shanon Divergence"""
    dist_mean = (dist1 + dist2) / 2.
    jsd = (F.kl_div(dist_mean.log(), dist1, reduction='none') + 
           F.kl_div(dist_mean.log(), dist2, reduction='none')) / 2.
    return jsd

class MeanAggregation(MessagePassing):
    """用于计算邻居标签分布的简单聚合器"""
    def __init__(self):
        super(MeanAggregation, self).__init__(aggr='mean')

    def forward(self, x, edge_index):
        # x: [N, C] (Distribution)
        # edge_index: [2, E]
        # 添加自环以包含自身信息
        edge_index_loop, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        return self.propagate(edge_index_loop, x=x)

@torch.no_grad()
def compute_tam_margins(output, edge_index, label, train_mask, aggregator, class_num_list, temp_phi, temp_gamma=0.4):
    """计算 ACM 和 ADM Margin"""
    n_cls = len(class_num_list)
    device = output.device
    
    # 1. Class-wise Temperature (用于未标记节点的预测校准)
    cls_num_tensor = torch.FloatTensor(class_num_list).to(device)
    cls_num_ratio = cls_num_tensor / cls_num_tensor.sum()
    cls_num_ratio = cls_num_ratio * temp_gamma + (1 - temp_gamma)
    max_beta = torch.max(cls_num_ratio)
    
    # 计算温度
    cls_temperature = (temp_phi * (cls_num_ratio + 1 - max_beta)).unsqueeze(0)
    temp = 1 / cls_temperature

    # 2. Predict & Calibrate Unlabeled Nodes
    agg_out = F.softmax(output.detach() / temp, dim=1)
    
    # 对于训练节点，强制使用真实标签 (One-hot)
    # 注意：这里的 label 是全图 label，利用 train_mask 筛选
    labels_onehot = F.one_hot(label, num_classes=n_cls).float()
    agg_out[train_mask] = labels_onehot[train_mask]
    
    # 3. 聚合邻居分布 (Neighbor Label Distribution, NLD)
    neighbor_dist = aggregator(agg_out, edge_index) # [N, C]
    # 只关注训练集节点的 NLD (因为 Loss 只算在训练集上)
    train_neighbor_dist = neighbor_dist[train_mask] 

    # 4. 计算类间连接矩阵 (Class-wise Connectivity Matrix)
    # C[i] = Average NLD of all nodes belonging to class i
    connectivity_matrix = []
    train_labels = label[train_mask]
    
    for c in range(n_cls):
        c_mask = (train_labels == c)
        if c_mask.sum() > 0:
            connectivity_matrix.append(train_neighbor_dist[c_mask].mean(dim=0))
        else:
            # Fallback if a class has no training samples (unlikely but possible)
            connectivity_matrix.append(torch.ones(n_cls).to(device) / n_cls)
            
    connectivity_matrix = torch.stack(connectivity_matrix, dim=0) # [C, C]

    # 数值稳定性处理
    train_neighbor_dist = train_neighbor_dist.clamp(min=1e-6)
    connectivity_matrix = connectivity_matrix.clamp(min=1e-6)
    
    # ==========================
    # 5. Compute ACM (Anomalous Connectivity Margin)
    # ==========================
    # center_mask[i][c] = 1 if node i is class c
    center_mask = labels_onehot[train_mask].bool()
    
    # Dy,y: 节点 v 的 NLD 中，属于 v 自身类别 y 的比例
    # Cy,y: 类别 y 的平均 NLD 中，属于类别 y 的比例 (Class Homophily)
    D_yy = train_neighbor_dist[center_mask].unsqueeze(1) # [N_train, 1]
    C_yy = torch.diagonal(connectivity_matrix).unsqueeze(1) # [C, 1]
    C_yy_expanded = C_yy[train_labels] # [N_train, 1]
    
    # ACM 公式: -log( (Cyy/Dyy) * (Dvt/Cyt) )
    # Dvt: 节点 v 的 NLD 分布
    # Cyt: 类别 y 的平均 NLD 分布
    ratio_1 = C_yy_expanded / D_yy
    ratio_2 = connectivity_matrix[train_labels] / train_neighbor_dist
    
    acm = ratio_1 * ratio_2
    # 为了避免 log(x) x>1 导致负数 margin，截断一下? 论文公式其实是 -max(log(...), 0)
    # 这里的 acm 变量目前存的是 log 里面的内容
    acm = torch.log(acm.clamp(min=1e-8))
    acm = -torch.max(acm, torch.zeros_like(acm))
    
    # 自身类别的 Margin 设为 0
    acm[center_mask] = 0

    # ==========================
    # 6. Compute ADM (Anomalous Distribution Margin)
    # ==========================
    # 计算类别之间的距离 (JS Divergence)
    # cls_pair_jsd[i, j] = JS(C_i, C_j)
    cls_pair_jsd = compute_jsd(connectivity_matrix.unsqueeze(0), connectivity_matrix.unsqueeze(1)).sum(dim=-1)
    cls_pair_jsd = cls_pair_jsd.clamp(min=1e-6)
    
    # 计算节点 v 与其自身类别 y 的距离: JS(D_v, C_y)
    self_kl = compute_jsd(train_neighbor_dist, connectivity_matrix[train_labels]).sum(dim=-1, keepdim=True)
    
    # 计算节点 v 与目标类别 t 的距离: JS(D_v, C_t)
    # neighbor_kl[v, t]
    neighbor_kl = compute_jsd(train_neighbor_dist.unsqueeze(1), connectivity_matrix.unsqueeze(0)).sum(dim=-1)
    
    # Cosine 角度计算 (Eq 7 & 8)
    # cos A = (a^2 + b^2 - c^2) / 2ab
    # a = self_kl, b = cls_pair_jsd, c = neighbor_kl
    b_sq = (cls_pair_jsd**2)[train_labels] # [N_train, C]
    
    # ADM 公式
    numerator = self_kl**2 + b_sq - neighbor_kl**2
    denominator = 2 * b_sq
    
    adm = - numerator / denominator
    adm[center_mask] = 0
    
    return acm, adm


class TAM(nn.Module):
    def __init__(self, config, dataset, logger):
        super(TAM, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # Params
        self.lr = config.lr
        self.weight_decay = config.weight_decay
        self.epochs = config.epochs
        self.dropout = config.dropout
        
        self.tam_alpha = config.tam_alpha
        self.tam_beta = config.tam_beta
        self.temp_phi = config.tam_temp_phi
        self.warmup = config.tam_warmup
        
        # Data Preparation
        self.idx_train = torch.tensor(dataset.train_idx, device=self.device)
        self.idx_val = torch.tensor(dataset.val_idx, device=self.device)
        self.idx_test = torch.tensor(dataset.test_idx, device=self.device)
        self.labels = dataset.y.to(self.device)
        
        # Mask Creation (Required for TAM logic)
        self.train_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        self.train_mask[self.idx_train] = True
        
        # Class Statistics (For temperature)
        stats = self.labels[self.idx_train]
        self.class_num_list = []
        for i in range(self.num_classes):
            self.class_num_list.append((stats == i).sum().item())
            
        # Adj & Edge Index
        # Backbone GCN 需要 adj (SparseTensor or CSR)
        self.adj = self._get_adj(dataset.adj)
        # TAM Aggregator 需要 edge_index (Tensor [2, E])
        self.edge_index = self._get_edge_index(dataset).to(self.device)
        
        # Models
        self.model = GCN(
            in_feats=self.feat_dim, 
            hidden_feats=config.hidden_dim, 
            num_classes=self.num_classes, 
            dropout_rate=self.dropout
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.aggregator = MeanAggregation().to(self.device)
        
        self.final_pred = None

    def _get_adj(self, adj):
        # 确保是 GCN 需要的格式
        if sp.issparse(adj):
            return adj # GCN preprocess 会处理它
        return adj

    def _get_edge_index(self, dataset):
        # 如果 dataset 已经有 edge_index (PyG object)
        if hasattr(dataset, 'edge_index') and dataset.edge_index is not None:
            return dataset.edge_index
        # 否则从 adj 转换
        if sp.issparse(dataset.adj):
            coo = dataset.adj.tocoo()
            row = torch.from_numpy(coo.row)
            col = torch.from_numpy(coo.col)
            return torch.stack([row, col], dim=0).long()
        return torch.tensor([]) # Should not happen

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting TAM Training...")
        
        features = self.dataset.x.to(self.device)
        # GCN 预处理
        self.model.preprocess(self.adj, features)
        
        best_val = 0
        best_test = 0
        
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            self.optimizer.zero_grad()
            
            # 1. Forward
            logits = self.model.model_forward(None, self.device)
            
            # 2. TAM Adjustment
            # 只有在 warmup 之后才调整 margin
            if epoch > self.warmup:
                acm, adm = compute_tam_margins(
                    logits, self.edge_index, self.labels, self.train_mask, 
                    self.aggregator, self.class_num_list, self.temp_phi
                )
                
                # Apply Margins to Training Logits
                train_logits = logits[self.idx_train]
                # ACM: Increase margin means subtracting from logit? 
                # Paper Eq(5): L(l_v + alpha*m_ACM + beta*m_ADM, y_v)
                # 这里的 m_ACM 和 m_ADM 已经是计算好的 adjustment term
                
                logits_adjusted = train_logits + self.tam_alpha * acm + self.tam_beta * adm
            else:
                logits_adjusted = logits[self.idx_train]
            
            # 3. Loss
            loss = F.cross_entropy(logits_adjusted, self.labels[self.idx_train])
            loss.backward()
            self.optimizer.step()
            
            # 4. Validation
            with torch.no_grad():
                self.model.eval()
                val_logits = self.model.model_forward(None, self.device)
                val_acc = accuracy(val_logits[self.idx_val], self.labels[self.idx_val])
                test_acc = accuracy(val_logits[self.idx_test], self.labels[self.idx_test])
                
                if val_acc > best_val:
                    best_val = val_acc
                    best_test = test_acc
                    self.final_pred = val_logits
            
            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: Loss {loss.item():.4f} | Val: {val_acc:.2f} | Test: {test_acc:.2f}")

        if self.logger: 
            self.logger.info(f"TAM Training Finished. Best Test Acc: {best_test:.2f}")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        # TAM 也是 End-to-End 分类器，直接评估预测结果
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
            
        test_acc = accuracy(self.final_pred[self.idx_test], self.labels[self.idx_test])
        return test_acc
