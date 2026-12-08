import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from copy import deepcopy

# 引入基础组件
from backbone.gcn import GCN
from utils.utils import accuracy, EdgeStructure

class GraphSHA(nn.Module):
    def __init__(self, config, dataset, logger):
        super(GraphSHA, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        self.labels = dataset.y.to(self.device)
        self.train_idx = torch.tensor(dataset.train_idx).to(self.device)
        
        # 1. 预计算邻居分布 (参考 neighbor_dist.py)
        # 这一步计算 PPR/HK 矩阵，用于 SemiMixup 的边采样概率
        self.neighbor_dist_list = self._prepare_neighbor_dist()
        
        # 2. 统计训练集信息
        self.class_num_list, self.idx_info_local = self._get_train_stats()
        
        # 3. 初始化 Backbone (GraphSHA 训练的是一个增强后的分类器)
        self.model = GCN(
            in_feats=self.feat_dim, 
            hidden_feats=config.hidden_dim, 
            num_classes=self.num_classes, 
            dropout_rate=config.dropout
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.final_pred = None

    def _prepare_neighbor_dist(self):
        """完全对齐 neighbor_dist.py 的逻辑：计算扩散矩阵并进行 Top-K 截断"""
        adj = self.dataset.adj
        if not sp.issparse(adj): adj = sp.csr_matrix(adj)
        n = self.num_nodes
        
        # A_tilde = A + I
        A_tilde = adj + sp.eye(n)
        D_inv_sqrt = np.power(np.array(A_tilde.sum(axis=1)), -0.5).flatten()
        D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
        D_mat = sp.diags(D_inv_sqrt)
        # H = D^-0.5 * A_tilde * D^-0.5
        H = D_mat.dot(A_tilde).dot(D_mat).todense()
        
        if self.config.graphsha_gdc == 'ppr':
            alpha = 0.05
            S = alpha * np.linalg.inv(np.eye(n) - (1 - alpha) * H)
        else:
            # Heat Kernel
            from scipy.linalg import expm
            t = 5.0
            S = expm(-t * (np.eye(n) - H))
        
        # Top-K 截断 (保持图的稀疏性)
        k = 128
        for i in range(n):
            row = np.array(S[i]).flatten()
            idx = np.argpartition(row, n - k)[:n - k]
            row[idx] = 0.0
            sum_row = row.sum()
            if sum_row > 0:
                S[i] = row / sum_row
                
        return torch.FloatTensor(S).to(self.device)

    def _get_train_stats(self):
        """统计训练集中各类的分布情况"""
        train_labels = self.labels[self.train_idx]
        class_num_list = []
        idx_info_local = []
        for i in range(self.num_classes):
            cls_mask = (train_labels == i)
            cls_idx_in_train = torch.nonzero(cls_mask, as_tuple=False).view(-1)
            idx_info_local.append(cls_idx_in_train)
            class_num_list.append(cls_idx_in_train.numel())
        return class_num_list, idx_info_local

    def _sampling_node_source(self, logits):
        """对齐 gens.py 的逻辑：采样 Source (硬样本) 和 Destination (邻居类)"""
        # 确定合成数量
        if self.config.graphsha_max:
            target_num = max(self.class_num_list)
        else:
            target_num = int(sum(self.class_num_list) / self.num_classes)
            
        sampling_list = (target_num * torch.ones(self.num_classes) - torch.tensor(self.class_num_list)).clamp(min=0)
        
        probs_train = F.softmax(logits[self.train_idx] / self.config.graphsha_tau, dim=1).detach()
        src_idx_all, dst_idx_all = [], []

        for c, num in enumerate(sampling_list):
            num = int(num.item())
            if num <= 0: continue
            
            # 1. 采样 Source (寻找硬样本：1 - 预测正确的概率)
            c_nodes_local = self.idx_info_local[c]
            if c_nodes_local.numel() == 0:
                continue
            prob_src = 1 - probs_train[c_nodes_local, c]
            sel_src_idx = torch.multinomial(prob_src + 1e-12, num, replacement=True)
            src_idx = self.train_idx[c_nodes_local[sel_src_idx]]
            
            # 2. 采样辅助类 (找该类节点最容易被误分成的类)
            conf_src = probs_train[c_nodes_local[sel_src_idx]]
            if not self.config.graphsha_no_mask:
                conf_src[:, c] = 0 # 屏蔽自身类
            neighbor_cls = torch.multinomial(conf_src + 1e-12, 1).squeeze()
            if neighbor_cls.dim() == 0: neighbor_cls = neighbor_cls.unsqueeze(0)
            
            # 3. 采样 Destination
            dst_idx = []
            for target_c in neighbor_cls.tolist():
                # 寻找目标类中长得最像少数类 c 的点
                prob_dst = probs_train[self.idx_info_local[target_c], c]
                sel_dst_idx = torch.multinomial(prob_dst + 1e-12, 1)
                dst_idx.append(self.train_idx[self.idx_info_local[target_c][sel_dst_idx]])
            
            src_idx_all.append(src_idx)
            dst_idx_all.append(torch.tensor(dst_idx, device=self.device))
            
        if not src_idx_all: return None, None
        return torch.cat(src_idx_all), torch.cat(dst_idx_all)

    def _edge_index_to_sparse_adj(self, edge_index, size):
        """将 edge_index 转为 backbone GCN 需要的稀疏 adj 张量"""
        return torch.sparse_coo_tensor(
            edge_index, 
            torch.ones(edge_index.shape[1], device=self.device), 
            (size, size)
        ).coalesce()

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting GraphSHA (Label Imbalance) Training...")
        x_orig = self.dataset.x.to(self.device)
        
        # 获取原始 edge_index
        coo = self.dataset.adj.tocoo()
        edge_index_orig = torch.stack([torch.LongTensor(coo.row), torch.LongTensor(coo.col)]).to(self.device)
        adj_orig_sparse = self._edge_index_to_sparse_adj(edge_index_orig, self.num_nodes)
        
        # 初始 Logits 用于 Warmup
        self.model.eval()
        with torch.no_grad():
            prev_out = self.model(x_orig, adj_orig_sparse)
            
        for epoch in range(self.config.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            
            if epoch >= self.config.graphsha_warmup:
                # --- 数据合成阶段 ---
                src_idx, dst_idx = self._sampling_node_source(prev_out)
                
                if src_idx is not None:
                    # 1. 特征合成 (Eq 4)
                    lam = torch.distributions.beta.Beta(1, 100).sample((len(src_idx), 1)).to(self.device)
                    x_syn = lam * x_orig[src_idx] + (1 - lam) * x_orig[dst_idx]
                    x_aug = torch.cat([x_orig, x_syn], dim=0)
                    y_aug = torch.cat([self.labels, self.labels[src_idx]], dim=0)
                    
                    # 2. SemiMixup 边采样 (核心：只采样 v_anc 的邻居)
                    new_rows, new_cols = [], []
                    for i, v_anc in enumerate(src_idx):
                        probs = self.neighbor_dist_list[v_anc]
                        # 采样度数 (参考原节点的度)
                        num_neighs = max(int(self.dataset.adj[v_anc.item()].sum()), 5)
                        neigh_inds = torch.multinomial(probs + 1e-12, num_neighs, replacement=True)
                        
                        new_rows.append(torch.full((num_neighs,), self.num_nodes + i, device=self.device))
                        new_cols.append(neigh_inds)
                    
                    new_edges = torch.stack([torch.cat(new_rows), torch.cat(new_cols)], dim=0)
                    edge_aug_index = torch.cat([edge_index_orig, new_edges, new_edges.flip(0)], dim=1)
                    adj_aug_sparse = self._edge_index_to_sparse_adj(edge_aug_index, self.num_nodes + len(src_idx))
                    
                    # 3. 训练
                    logits_all = self.model(x_aug, adj_aug_sparse)
                    train_mask_aug = torch.zeros(len(y_aug), dtype=torch.bool, device=self.device)
                    train_mask_aug[self.train_idx] = True
                    train_mask_aug[self.num_nodes:] = True
                    
                    loss = F.cross_entropy(logits_all[train_mask_aug], y_aug[train_mask_aug])
                    prev_out = logits_all[:self.num_nodes].detach()
                else:
                    logits = self.model(x_orig, adj_orig_sparse)
                    loss = F.cross_entropy(logits[self.train_idx], self.labels[self.train_idx])
            else:
                # --- Warmup 阶段 ---
                logits = self.model(x_orig, adj_orig_sparse)
                loss = F.cross_entropy(logits[self.train_idx], self.labels[self.train_idx])
                prev_out = logits.detach()
                
            loss.backward()
            self.optimizer.step()
            
            if debug and epoch % 20 == 0:
                self.model.eval()
                with torch.no_grad():
                    val_out = self.model(x_orig, adj_orig_sparse)
                    val_acc = accuracy(val_out[self.dataset.val_idx], self.labels[self.dataset.val_idx])
                self.logger.info(f"Epoch {epoch}: Loss {loss.item():.4f} | Val Acc: {val_acc:.2f}")

        self.model.eval()
        with torch.no_grad():
            self.final_pred = self.model(x_orig, adj_orig_sparse)

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None: raise RuntimeError("Run .train() first.")
        # GraphSHA 本身不修改原始图结构提供给外部，它输出的是在增强数据上训练好的模型预测
        test_acc = accuracy(self.final_pred[self.dataset.test_idx], self.labels[self.dataset.test_idx])
        if self.logger:
            self.logger.info(f"Tail-GNN Final Test Acc: {test_acc:.2f}%")
        return test_acc
