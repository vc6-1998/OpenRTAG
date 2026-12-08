import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from copy import deepcopy

# Benchmark 通用
from backbone.gcn import GCNLayer
from utils.utils import accuracy, scipy_sparse_to_sparse_tensor
from task.node_classification import node_classification_task

# --- 核心组件 (移植自 layers.py) ---

class Relation(nn.Module):
    """邻居平移模块：计算节点与邻居之间的语义联系"""
    def __init__(self, in_features):
        super(Relation, self).__init__()
        self.gamma_1 = nn.Linear(in_features, in_features, bias=False)
        self.gamma_2 = nn.Linear(in_features, in_features, bias=False)
        self.beta_1 = nn.Linear(in_features, in_features, bias=False)
        self.beta_2 = nn.Linear(in_features, in_features, bias=False)
        self.r = nn.Parameter(torch.FloatTensor(1, in_features))
        nn.init.xavier_uniform_(self.r)
        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, ft, neighbor):
        gamma = self.lrelu(self.gamma_1(ft) + self.gamma_2(neighbor)) + 1.0
        beta = self.lrelu(self.beta_1(ft) + self.beta_2(neighbor))
        r_v = gamma * self.r + beta
        # 模仿 TransE: h + r \approx t -> m = ft + r_v - neighbor
        return ft + r_v - neighbor

class Discriminator(nn.Module):
    """对抗判别器：区分 Head 节点和 Tail 节点的表示"""
    def __init__(self, in_features):
        super(Discriminator, self).__init__()
        self.d = nn.Linear(in_features, in_features)
        self.wd = nn.Linear(in_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, ft):
        ft = F.elu(self.d(ft))
        return self.sigmoid(self.wd(ft))

# --- 核心模型 ---

class TailGNN_Model(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(TailGNN_Model, self).__init__()
        self.nhid = nhid
        self.dropout = dropout

        # 第一层
        self.r1 = Relation(nfeat)
        self.gc1 = GCNLayer(nfeat, nhid)
        
        # 第二层
        self.r2 = Relation(nhid)
        self.gc2 = GCNLayer(nhid, nclass)

    def forward(self, x, adj, is_head, norm_degree):
        """
        x: 特征
        adj: 邻接矩阵 (normalized)
        is_head: 是否作为 head 处理 (如果不，则使用平移增强)
        norm_degree: 节点的度数归一化因子
        """
        # --- Layer 1 ---
        neighbor1 = torch.spmm(adj, x)
        m1 = self.r1(x, neighbor1)
        
        h_k1 = self.gc1(x, adj)
        if is_head:
            x1 = h_k1
        else:
            # 补全低度数节点邻居信息
            h_s1 = torch.mm(m1, self.gc1.linear.weight.t())
            x1 = (h_k1 + h_s1) / (norm_degree + 1)
            
        x1 = F.elu(x1)
        x1 = F.dropout(x1, self.dropout, training=self.training)

        # --- Layer 2 ---
        neighbor2 = torch.spmm(adj, x1)
        m2 = self.r2(x1, neighbor2)
        
        h_k2 = self.gc2(x1, adj)
        if is_head:
            x2 = h_k2
        else:
            h_s2 = torch.mm(m2, self.gc2.linear.weight.t())
            x2 = (h_k2 + h_s2) / (norm_degree + 1)
            
        # 返回预测结果以及两层的平移向量模长 (用于 Loss 约束)
        return x2, torch.norm(m1, dim=1), torch.norm(m2, dim=1)

# --- 主类适配 ---

class TailGNN(nn.Module):
    def __init__(self, config, dataset, logger):
        super(TailGNN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes
        
        # 1. 识别 Head / Tail 节点
        self.degrees = self._get_degrees(dataset.adj).to(self.device)
        self.head_mask = self.degrees > config.tailgnn_sep_degree
        
        # 2. 数据准备：生成模拟的 Tail Adj (Link Dropout)
        self.adj_orig = self._prepare_adj(dataset.adj)
        self.adj_tail = self._prepare_tail_adj(dataset.adj, dataset.train_idx)
        
        # 度数归一化因子
        self.norm_orig = self.degrees.unsqueeze(1)
        # 注意：这里简化，假定 tail_adj 的度数逻辑与 orig 类似但减少了
        self.norm_tail = self.norm_orig * 0.5 

        # 3. 初始化模型
        self.model = TailGNN_Model(
            dataset.num_features, config.hidden_dim, self.num_classes, config.dropout
        ).to(self.device)
        
        self.disc = Discriminator(self.num_classes).to(self.device)
        
        self.opt_model = optim.Adam(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.opt_disc = optim.Adam(self.disc.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        
        self.final_pred = None

    def _get_degrees(self, adj):
        if sp.issparse(adj):
            return torch.tensor(np.array(adj.sum(1)).flatten(), dtype=torch.float)
        return adj.sum(1).float()

    def _prepare_adj(self, adj):
        # 简单的行归一化
        if not sp.issparse(adj): adj = sp.csr_matrix(adj)
        rowsum = np.array(adj.sum(1)).flatten()
        rowsum[rowsum == 0] = 1.
        adj_norm = sp.diags(1./rowsum).dot(adj)
        return scipy_sparse_to_sparse_tensor(adj_norm).to(self.device)

    def _prepare_tail_adj(self, adj, train_idx):
        """Link Dropout: 随机对训练集高度数节点删边，模拟尾部节点"""
        if not sp.issparse(adj): adj = sp.csr_matrix(adj)
        adj_tail = adj.copy().tolil()
        for i in train_idx:
            if self.head_mask[i]:
                # 找到邻居
                neighbors = adj[i].nonzero()[1]
                if len(neighbors) > self.config.tailgnn_k:
                    # 随机丢弃
                    drop_count = len(neighbors) - self.config.tailgnn_k
                    drop_idx = np.random.choice(neighbors, drop_count, replace=False)
                    for d in drop_idx:
                        adj_tail[i, d] = 0
                        adj_tail[d, i] = 0
        return self._prepare_adj(adj_tail.tocsr())

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting Tail-GNN Adversarial Training...")
        
        features = self.dataset.x.to(self.device)
        labels = self.dataset.y.to(self.device)
        train_idx = self.dataset.train_idx
        
        # 对抗标签
        head_label = torch.full((len(train_idx), 1), 1.0, device=self.device)
        tail_label = torch.full((len(train_idx), 1), 0.0, device=self.device)
        
        criterion = nn.BCELoss()

        for epoch in range(self.config.epochs):
            self.model.train()
            self.disc.train()
            
            # --- 1. 训练判别器 ---
            self.opt_disc.zero_grad()
            # 获取 Head 节点的表示 (使用原图)
            out_h, _, _ = self.model(features, self.adj_orig, True, self.norm_orig)
            # 获取模拟 Tail 节点的表示 (使用删边后的图)
            out_t, _, _ = self.model(features, self.adj_tail, False, self.norm_tail)
            
            prob_h = self.disc(out_h[train_idx])
            prob_t = self.disc(out_t[train_idx])
            
            loss_d = (criterion(prob_h, head_label) + criterion(prob_t, tail_label)) / 2
            loss_d.backward()
            self.opt_disc.step()
            
            # --- 2. 训练生成器/模型 ---
            self.opt_model.zero_grad()
            out_h, n1, n2 = self.model(features, self.adj_orig, True, self.norm_orig)
            out_t, _, _ = self.model(features, self.adj_tail, False, self.norm_tail)
            
            # 分类损失 (原图 + 模拟图)
            loss_cls = (F.cross_entropy(out_h[train_idx], labels[train_idx]) + 
                        F.cross_entropy(out_t[train_idx], labels[train_idx])) / 2
            
            # 对抗损失 (试图欺骗判别器，让模拟的 t 看起来像 h)
            prob_t_fake = self.disc(out_t[train_idx])
            loss_adv = criterion(prob_t_fake, head_label)
            
            # 模长约束损失 ( mu * norm )
            loss_norm = torch.mean(n1) + torch.mean(n2)
            
            loss_all = loss_cls + self.config.tailgnn_eta * loss_adv + self.config.tailgnn_mu * loss_norm
            loss_all.backward()
            self.opt_model.step()
            
            if debug and epoch % 20 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: Loss {loss_all.item():.4f} (Cls:{loss_cls.item():.4f}, Adv:{loss_adv.item():.4f})")

        # 最终预测
        self.model.eval()
        with torch.no_grad():
            # Head 节点保持原始聚合路径，Tail 节点使用 translation 增强路径。
            out_head, _, _ = self.model(features, self.adj_orig, True, self.norm_orig)
            out_tail, _, _ = self.model(features, self.adj_orig, False, self.norm_orig)
            final_out = out_head.clone()
            final_out[~self.head_mask] = out_tail[~self.head_mask]
            self.final_pred = final_out

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
        
        test_acc = accuracy(self.final_pred[self.dataset.test_idx], self.dataset.y[self.dataset.test_idx].to(self.device))
        if self.logger:
            self.logger.info(f"Tail-GNN Final Test Acc: {test_acc:.2f}%")
        return test_acc
