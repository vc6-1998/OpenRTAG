import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from copy import deepcopy

from backbone.gcn import GCN  # 使用你现有的Backbone
from task.node_classification import node_classification_task
from utils.utils import accuracy, scipy_sparse_to_sparse_tensor

class PatchGenerator(nn.Module):
    """
    GraphPatcher 的核心生成器：根据锚点特征生成虚拟邻居的特征
    对应论文中 f(.; phi) 的 MLP 部分
    """
    def __init__(self, input_dim, hidden_dim, dropout=0.5):
        super(PatchGenerator, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim) # 输出维度与特征维度一致
        )

    def forward(self, anchor_features):
        return self.mlp(anchor_features)

class GraphPatcher(nn.Module):
    def __init__(self, config, dataset, logger):
        super(GraphPatcher, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.input_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # 1. 初始化目标 GNN (Target GNN)
        # GraphPatcher 需要一个预训练好的 GNN 来进行蒸馏/重构
        self.target_gnn = GCN(
            in_feats=self.input_dim,
            hidden_feats=config.hidden_dim,
            num_classes=self.num_classes,
            dropout_rate=config.dropout
        ).to(self.device)
        
        # 2. 初始化生成器 (Patch Generator)
        self.generator = PatchGenerator(
            input_dim=self.input_dim,
            hidden_dim=config.gp_gen_hidden,
            dropout=config.dropout
        ).to(self.device)
        
        # 数据准备
        self.adj = dataset.adj
        self.features = dataset.x.to(self.device)
        self.labels = dataset.y.to(self.device)
        self.idx_train = torch.tensor(dataset.train_idx, device=self.device)
        self.idx_val = torch.tensor(dataset.val_idx, device=self.device)
        self.idx_test = torch.tensor(dataset.test_idx, device=self.device)

        # 预处理邻接矩阵 (归一化)
        self.adj_norm = self._preprocess_adj(self.adj)
        self.target_gnn.cached_adj = self.adj_norm # 缓存给 GCN 使用

        # 训练状态标志
        self.is_gnn_pretrained = False
        
    def _preprocess_adj(self, adj):
        # 复用 GCN 中的预处理逻辑或通用的预处理
        if not sp.issparse(adj):
            adj = sp.csr_matrix(adj)
        adj = adj + sp.eye(adj.shape[0])
        rowsum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        adj_normalized = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
        return scipy_sparse_to_sparse_tensor(adj_normalized).to(self.device)

    def _get_corrupted_adj(self, nodes, drop_rate):
        """
        模拟论文中的 Corruption Function T(.; t)
        对选定节点的邻居进行随机丢弃 (DropEdge restricted to ego-graphs)
        """
        # 为了效率，这里实现一个简化的全局 Mask 版本，但在计算 loss 时只关注选定节点
        # 在实际 GraphPatcher 实现中，通常是针对 Batch 里的节点做 Ego-graph 提取
        # 这里为了适配 OpenRTAG 的全图模式，我们采用构建临时稀疏矩阵的方法
        
        # 这里简单起见，我们生成一个临时的 Dropout 邻接矩阵
        # 注意：严格的 GraphPatcher 是对 Ego-graph 操作，这里做近似处理以适配全图架构
        indices = self.adj_norm._indices()
        values = self.adj_norm._values()
        
        # 随机 mask 掉一部分边
        mask = torch.rand_like(values) > drop_rate
        return torch.sparse_coo_tensor(indices[:, mask], values[mask], self.adj_norm.shape).to(self.device)

    def _inject_virtual_nodes(self, x, adj_tensor, anchor_indices, generated_feats):
        """
        将生成的虚拟节点注入到图中
        :param x: 当前特征矩阵
        :param adj_tensor: 当前邻接矩阵 (sparse)
        :param anchor_indices: 锚点索引
        :param generated_feats: 生成的虚拟节点特征
        """
        num_new_nodes = len(anchor_indices)
        num_orig_nodes = x.shape[0]
        
        # 1. 扩展特征矩阵
        new_x = torch.cat([x, generated_feats], dim=0)
        
        # 2. 扩展邻接矩阵
        # 虚拟节点索引: [num_orig_nodes, ..., num_orig_nodes + num_new_nodes - 1]
        virtual_indices = torch.arange(num_orig_nodes, num_orig_nodes + num_new_nodes, device=self.device)
        
        # 创建新边: virtual <-> anchor (双向)
        # source: virtual, target: anchor
        row = torch.cat([virtual_indices, anchor_indices])
        col = torch.cat([anchor_indices, virtual_indices])
        # 给新边赋予权重 (通常为 1.0 或平均权重，这里简化为 1.0)
        values = torch.ones(len(row), device=self.device)
        
        new_edges_indices = torch.stack([row, col], dim=0)
        
        # 合并原图边和新边
        orig_indices = adj_tensor._indices()
        orig_values = adj_tensor._values()
        
        final_indices = torch.cat([orig_indices, new_edges_indices], dim=1)
        final_values = torch.cat([orig_values, values])
        
        # 注意：这里没有重新归一化，为了效率近似处理，或者假设 Target GNN 对未归一化边有鲁棒性
        # 严格实现应该重新计算 Degree 并归一化
        new_shape = (num_orig_nodes + num_new_nodes, num_orig_nodes + num_new_nodes)
        new_adj = torch.sparse_coo_tensor(final_indices, final_values, new_shape).to(self.device)
        
        return new_x, new_adj

    def train(self, debug=False):
        # === Phase 1: Pre-train Target GNN (if not already trained) ===
        if not self.is_gnn_pretrained:
            if self.logger: self.logger.info("GraphPatcher: Phase 1 - Pre-training Target GNN...")
            optimizer_gnn = optim.Adam(self.target_gnn.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
            loss_fn = nn.CrossEntropyLoss()

            for epoch in range(self.config.gp_pretrain_ep):
                self.target_gnn.train()
                optimizer_gnn.zero_grad()
                logits = self.target_gnn(self.features, self.adj_norm)
                loss = loss_fn(logits[self.idx_train], self.labels[self.idx_train])
                loss.backward()
                optimizer_gnn.step()
                
                if debug and epoch % 50 == 0 and self.logger:
                    self.logger.info(f"Pretrain Ep {epoch}: Loss {loss.item():.4f}")
            
            self.is_gnn_pretrained = True
            # Freeze GNN
            for param in self.target_gnn.parameters():
                param.requires_grad = False
            self.target_gnn.eval()

        # === Phase 2: Train Patch Generator ===
        if self.logger: self.logger.info("GraphPatcher: Phase 2 - Training Generator (Iterative)...")
        optimizer_gen = optim.Adam(self.generator.parameters(), lr=self.config.gp_lr, weight_decay=self.config.weight_decay)
        
        # 按照论文，我们需要创建一个 Corruption Sequence
        # S(v) = [G'_m, ..., G'_1] with decreasing corruption strength
        # 例如: drop_rates = [0.8, 0.5, 0.2, 0.0]
        steps = self.config.gp_steps
        base_rate = self.config.gp_drop_rate
        drop_rates = [base_rate * (1 - i/steps) for i in range(steps)]
        
        batch_size = self.config.gp_batch_size
        train_nodes = self.idx_train
        
        for epoch in range(self.config.epochs): # 使用 config.epochs 控制生成器训练轮数
            self.generator.train()
            
            # Batch Training
            perm = torch.randperm(len(train_nodes))
            epoch_loss = 0
            
            for i in range(0, len(train_nodes), batch_size):
                batch_idx = train_nodes[perm[i:i+batch_size]]
                optimizer_gen.zero_grad()
                
                loss_batch = 0
                
                # 初始状态：最严重的损坏 (Heavily Corrupted)
                # 在论文中，我们从 heavily corrupted 开始，通过 patch 逼近 lightly corrupted
                current_adj = self._get_corrupted_adj(batch_idx, drop_rates[0])
                current_x = self.features
                
                # 获取 Target (Next Step) 的分布
                # 论文公式 (4): KL( fg(G'_{m+1}), fg(G^_m) )
                # 我们需要让 Patch 后的图 (G^_m) 逼近 下一级损坏图 (G'_{m+1}) 的输出
                
                # 初始 Patch 循环
                for step in range(steps - 1):
                    # 1. 目标：下一级（更轻微）损坏的图在 GNN 上的输出
                    target_drop = drop_rates[step+1]
                    target_adj = self._get_corrupted_adj(batch_idx, target_drop)
                    with torch.no_grad():
                        # 注意：GNN 输入全图，但我们只取 batch nodes 的输出计算 Loss
                        target_logits = self.target_gnn(self.features, target_adj)[batch_idx]
                        target_dist = F.softmax(target_logits, dim=1)
                    
                    # 2. 生成 Patch
                    # 生成器输入：锚点当前的特征（在这个简易版中就是原始特征，也可以是 GNN 的 embedding）
                    patch_feats = self.generator(self.features[batch_idx])
                    
                    # 3. 将 Patch 注入当前图
                    patched_x, patched_adj = self._inject_virtual_nodes(current_x, current_adj, batch_idx, patch_feats)
                    
                    # 4. 获取 Patch 后的预测
                    # 注意：GNN 输出维度变大了 (N + batch_size)，我们要取原来的 batch_idx 对应的输出
                    pred_logits = self.target_gnn(patched_x, patched_adj)[batch_idx]
                    pred_log_dist = F.log_softmax(pred_logits, dim=1)
                    
                    # 5. 计算 KL Loss
                    loss_step = F.kl_div(pred_log_dist, target_dist, reduction='batchmean')
                    loss_batch += loss_step
                    
                    # 更新当前图状态，用于下一次迭代 (Recursive Patching)
                    # 为了避免显存爆炸，我们在代码实现中通常不保留计算图跨 step，
                    # 但 GraphPatcher 的核心是 iterative，这里简化为每一步只 patch 一次，
                    # 下一步基于新的 corruption level 重新开始，或者累积 patch (累积比较复杂，这里采用 Step-wise 逼近)
                    current_adj = patched_adj # 逻辑上应该基于 patch 后的图继续，但 tensor 维度变化处理复杂
                    current_x = patched_x
                
                # Final Reconstruction Loss (逼近原图)
                # 对应论文 Equation (6) L_recon
                with torch.no_grad():
                    orig_logits = self.target_gnn(self.features, self.adj_norm)[batch_idx]
                    orig_dist = F.softmax(orig_logits, dim=1)
                
                patch_feats_final = self.generator(self.features[batch_idx])
                patched_x_final, patched_adj_final = self._inject_virtual_nodes(current_x, current_adj, batch_idx, patch_feats_final)
                pred_logits_final = self.target_gnn(patched_x_final, patched_adj_final)[batch_idx]
                
                loss_recon = F.kl_div(F.log_softmax(pred_logits_final, dim=1), orig_dist, reduction='batchmean')
                
                total_loss = loss_batch + self.config.gp_alpha * loss_recon
                total_loss.backward()
                optimizer_gen.step()
                epoch_loss += total_loss.item()

            if debug and epoch % 20 == 0 and self.logger:
                self.logger.info(f"Generator Ep {epoch}: Loss {epoch_loss:.4f}")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if not self.is_gnn_pretrained:
            raise RuntimeError("Run .train() first.")
        
        self.generator.eval()
        self.target_gnn.eval()
        
        # Test-time Augmentation
        # 对测试集节点进行 Patching
        # 论文建议：Patch low-degree nodes. 
        # 为了通用性，我们可以 Patch 所有测试节点，或者根据 Degree 阈值 Patch
        
        test_idx = self.idx_test
        
        # 简单的 batch 处理测试集以免 OOM
        batch_size = self.config.gp_batch_size
        preds_list = []
        labels_list = []
        
        with torch.no_grad():
            for i in range(0, len(test_idx), batch_size):
                batch_nodes = test_idx[i:i+batch_size]
                
                # 1. 生成 Patch
                patch_feats = self.generator(self.features[batch_nodes])
                
                # 2. 注入 Patch (到原图)
                # 在测试时，我们是在原图基础上加 Patch 来增强
                patched_x, patched_adj = self._inject_virtual_nodes(self.features, self.adj_norm, batch_nodes, patch_feats)
                
                # 3. 预测
                logits = self.target_gnn(patched_x, patched_adj)
                preds_list.append(logits[batch_nodes])
                labels_list.append(self.labels[batch_nodes])
        
        final_preds = torch.cat(preds_list, dim=0)
        final_labels = torch.cat(labels_list, dim=0)
        
        test_acc = accuracy(final_preds, final_labels)
        
        if self.logger:
            self.logger.info(f"GraphPatcher Test Accuracy: {test_acc:.2f}%")
        return test_acc
