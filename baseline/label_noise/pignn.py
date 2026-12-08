import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp

from backbone.gcn import GCN  # 复用你现有的 GCN backbone
from utils.utils import accuracy

# ==========================================
# 0. 辅助模块：动态稀疏矩阵归一化与负采样
# ==========================================
def normalize_sparse_adj(edge_index, edge_weight, num_nodes, device):
    """动态给边加上自环，并计算对称归一化邻接矩阵 D^{-0.5} A D^{-0.5}"""
    loop_index = torch.arange(num_nodes, device=device).unsqueeze(0).repeat(2, 1)
    loop_weight = torch.ones(num_nodes, device=device)
    
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=device)
        
    edge_index = torch.cat([edge_index, loop_index], dim=1)
    edge_weight = torch.cat([edge_weight, loop_weight], dim=0)
    
    adj = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes)).coalesce()
    indices = adj.indices()
    values = adj.values()
    
    row_sum = torch.zeros(num_nodes, device=device)
    row_sum.scatter_add_(0, indices[0], values)
    
    d_inv_sqrt = row_sum.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    
    norm_values = values * d_inv_sqrt[indices[0]] * d_inv_sqrt[indices[1]]
    return torch.sparse_coo_tensor(indices, norm_values, (num_nodes, num_nodes)).coalesce()

def negative_sampling(edge_index, num_nodes, num_neg_samples):
    """采样与原图边不重合、且互不重复的负边。"""
    device = edge_index.device

    # 这里在每次训练开始只执行一次，优先保证负边标签的正确性。
    existing_edges = {
        (int(src), int(dst))
        for src, dst in edge_index.t().detach().cpu().tolist()
    }
    negative_edges = []
    sampled_edges = set()

    while len(negative_edges) < num_neg_samples:
        remaining = num_neg_samples - len(negative_edges)
        sample_size = max(remaining * 2, 1024)
        row = torch.randint(0, num_nodes, (sample_size,), device=device)
        col = torch.randint(0, num_nodes, (sample_size,), device=device)

        for src, dst in zip(row.detach().cpu().tolist(), col.detach().cpu().tolist()):
            edge = (int(src), int(dst))
            if src == dst or edge in existing_edges or edge in sampled_edges:
                continue
            sampled_edges.add(edge)
            negative_edges.append(edge)
            if len(negative_edges) == num_neg_samples:
                break

    negative_edge_index = torch.tensor(negative_edges, dtype=torch.long, device=device).t().contiguous()
    return negative_edge_index

# ==========================================
# 1. PI-GNN 核心模块
# ==========================================

class PIGNN_Model(nn.Module):
    """
    PI-GNN 的单分支模型。
    包含一个 GCN 和一个基于内积的 PI 标签解码器。
    """
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super(PIGNN_Model, self).__init__()
        self.gcn = GCN(in_feats=in_channels, hidden_feats=hidden_channels, num_classes=out_channels, dropout_rate=dropout)
        # 解码器就是求内积，所以不需要参数
        
    def forward(self, x, norm_adj):
        # 1. 提取节点特征并分类 (对应 f_t 或 f_e 的主干)
        logits = self.gcn(x, norm_adj)
        return F.log_softmax(logits, dim=1)

    def decode_edges(self, x, norm_adj, edge_index):
        """
        仅在给定的边 (edge_index) 上计算内积，避免 OOM。
        这对应原代码的 InnerProductDecoder。
        """
        # 注意：这里的 x 是原始特征，经过 GCN 得到的其实是 Logits
        # 根据原代码 PIGNN.py:
        # x = self.GCN(x, adj)
        # x_product = self.dc(x)  <- 它是用 Logits 算内积！
        logits = self.gcn(x, norm_adj)
        
        # 获取源节点和目标节点的 Logits
        z_src = logits[edge_index[0]]
        z_dst = logits[edge_index[1]]
        
        # 计算内积 z_i^T * z_j
        edge_scores = (z_src * z_dst).sum(dim=-1)
        return edge_scores, logits


# ==========================================
# 2. OpenRTAG 标准 Baseline Wrapper
# ==========================================
class PIGNN(nn.Module):
    def __init__(self, config, dataset,logger):
        super(PIGNN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes
        self.num_features = dataset.num_features
        
        # 提取数据并转移到设备
        self.features = dataset.x.to(self.device)
        self.labels = dataset.y.to(self.device)
        self.train_idx = torch.tensor(dataset.train_idx, dtype=torch.long, device=self.device)
        self.val_idx = torch.tensor(dataset.val_idx, dtype=torch.long, device=self.device)
        self.test_idx = torch.tensor(dataset.test_idx, dtype=torch.long, device=self.device)
        
        # 提取原始边索引 (转为 2xE 格式)
        if sp.issparse(dataset.adj):
            adj_coo = dataset.adj.tocoo()
            self.edge_index = torch.stack([torch.tensor(adj_coo.row), torch.tensor(adj_coo.col)], dim=0).to(self.device)
        else:
            self.edge_index = dataset.adj._indices().to(self.device)
            
        # 预计算归一化的邻接矩阵 (全程不变)
        self.norm_adj = normalize_sparse_adj(self.edge_index, None, self.num_nodes, self.device)

        # === PI-GNN 核心：解耦的双分支模型 ===
        # 1. model_mi (f_e): 负责估计 PI 标签
        self.model_mi = PIGNN_Model(
            in_channels=self.num_features, 
            hidden_channels=config.hidden_dim, 
            out_channels=self.num_classes, 
            dropout=config.dropout
        ).to(self.device)
        
        # 2. model (f_t): 负责节点分类
        self.model = PIGNN_Model(
            in_channels=self.num_features, 
            hidden_channels=config.hidden_dim, 
            out_channels=self.num_classes, 
            dropout=config.dropout
        ).to(self.device)

        self.optim_mi = torch.optim.Adam(
            self.model_mi.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        
        self.optim = torch.optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        
        self.best_model_wts = None
        self.final_pred = None

    def train(self, debug=False):
        if self.logger:
            self.logger.info("Starting PI-GNN Training (Edge-based Sampling)...")
            
        best_val_acc = 0.0
        
        # 预先生成一次负样本，数量与正样本一致
        num_edges = self.edge_index.shape[1]
        neg_edge_index = negative_sampling(self.edge_index, self.num_nodes, num_edges)
        
        # 构建计算 PI Loss 需要的正负样本对
        all_edge_index = torch.cat([self.edge_index, neg_edge_index], dim=1)
        # 真实的 PI 标签：正边为 1，负边为 0
        true_pi_labels = torch.cat([torch.ones(num_edges, device=self.device), 
                                    torch.zeros(neg_edge_index.shape[1], device=self.device)])
        
        # 动态计算权重规范化系数 (取代原版的 norm 和 pos_weight)
        # 因为我们是 1:1 采样，所以 pos_weight 设为 1.0 即可，不需要原版那么复杂的缩放
        pos_weight = torch.tensor([1.0], device=self.device)

        for epoch in range(self.config.epochs):
            self.model.train()
            self.model_mi.train()
            self.optim.zero_grad()
            self.optim_mi.zero_grad()

            # ==========================================
            # 步骤 1: 训练 model_mi (f_e) 估计 PI 标签
            # ==========================================
            # 获取所有采样边上的内积得分
            out_product_mi, _ = self.model_mi.decode_edges(self.features, self.norm_adj, all_edge_index)
            
            # PI 估计器的 Loss：用内积得分去拟合真实的拓扑连通性 (BCE)
            loss_mi = F.binary_cross_entropy_with_logits(out_product_mi, true_pi_labels, pos_weight=pos_weight)
            loss_mi.backward()
            self.optim_mi.step()

            # ==========================================
            # 步骤 2: 计算置信度 Mask
            # ==========================================
            with torch.no_grad():
                # 重新前向传播一次获取最新的得分
                out_product_mi_latest, _ = self.model_mi.decode_edges(self.features, self.norm_adj, all_edge_index)
                # Sigmoid 得到 0~1 的预测概率
                pred_prob = torch.sigmoid(out_product_mi_latest)
                
                # 构造 Mask：
                # 如果是真实的边(正样本)，Mask 就是它预测有边的概率 (pred_prob)
                # 如果是虚假的边(负样本)，Mask 就是它预测没边的概率 (1 - pred_prob)
                mask = torch.empty_like(pred_prob)
                pos_mask = true_pi_labels.bool()
                neg_mask = ~pos_mask
                
                mask[pos_mask] = pred_prob[pos_mask]
                mask[neg_mask] = 1.0 - pred_prob[neg_mask]

            # ==========================================
            # 步骤 3: 训练 model (f_t) 进行节点分类
            # ==========================================
            # 分类模型在所有采样边上的内积得分，以及节点分类的 Logits
            out_product, logits = self.model.decode_edges(self.features, self.norm_adj, all_edge_index)
            
            # 分类损失 (仅在训练集上)
            # 注意：PIGNN 用的 nll_loss，传入的是 Logits (经过 log_softmax)
            loss_train = F.nll_loss(logits[self.train_idx], self.labels[self.train_idx])
            
            # 加入 PI 标签正则化损失 (如果超过 Start Epoch)
            if epoch > self.config.pignn_start_epoch:
                # 核心机制：利用 f_e 估计出的 Mask 作为权重，强制 f_t 的边预测向真实拓扑对齐
                bce_loss = F.binary_cross_entropy_with_logits(out_product, true_pi_labels, pos_weight=pos_weight, reduction='none')
                loss_context = (bce_loss * mask.detach()).mean()
            else:
                # Warm-up 阶段：不使用 Mask 加权
                loss_context = F.binary_cross_entropy_with_logits(out_product, true_pi_labels, pos_weight=pos_weight)
            
            # PI-GNN 把分类损失和边预测损失加在一起优化
            total_loss = loss_train + self.config.pignn_alpha * loss_context
            total_loss.backward()
            self.optim.step()

            # --- 验证阶段 ---
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(self.features, self.norm_adj)
                val_acc = accuracy(val_logits[self.val_idx], self.labels[self.val_idx])

            # 保存最优模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.best_model_wts = copy.deepcopy(self.model.state_dict())

            if debug and epoch % 10 == 0 and self.logger:
                train_acc = accuracy(logits[self.train_idx], self.labels[self.train_idx])
                self.logger.info(f"Epoch {epoch:04d} | Loss_mi: {loss_mi.item():.4f} | Loss_cls: {total_loss.item():.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        # 训练结束，加载最优权重进行最终推理
        self.model.load_state_dict(self.best_model_wts)
        self.model.eval()
        with torch.no_grad():
            self.final_pred = self.model(self.features, self.norm_adj)

        if self.logger:
            self.logger.info("PI-GNN Training Finished.")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None:
            raise RuntimeError("Please call train() before evaluation().")
        
        test_acc = accuracy(self.final_pred[self.test_idx], self.labels[self.test_idx])
        if self.logger:
            self.logger.info(f"PI-GNN Test Accuracy: {test_acc:.2f}%")
            
        return test_acc
