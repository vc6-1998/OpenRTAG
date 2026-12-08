import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from copy import deepcopy

# Benchmark 通用
from utils.utils import accuracy
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task
from backbone.gcn import GCNLayer  # 复用 GCNLayer

# --- 辅助模块: Focal Loss ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

# --- 辅助模块: 课程学习调度器 (from utils.py) ---
def scheduler(epoch, total_epochs):
    # Convex scheduler
    return np.cos((epoch * np.pi) / (total_epochs * 2))

# --- 模型架构 ---
class GNN_Classifier(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GNN_Classifier, self).__init__()
        self.gc1 = GCNLayer(nfeat, nhid)
        self.gc2 = GCNLayer(nhid, nclass)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x

class LTE4G_Core(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, sep_point):
        super(LTE4G_Core, self).__init__()
        # 1. Encoder (Shared)
        self.encoder = GCNLayer(nfeat, nhid)
        
        # 2. Original Classifier
        self.classifier_og = GCNLayer(nhid, nclass)
        
        # 3. Experts & Students
        self.expert_dict = nn.ModuleDict()
        
        n_head_cls = sep_point
        n_tail_cls = nclass - sep_point
        
        # Experts
        self.expert_dict['HH'] = GNN_Classifier(nhid, nhid, n_head_cls, dropout)
        self.expert_dict['HT'] = GNN_Classifier(nhid, nhid, n_head_cls, dropout)
        self.expert_dict['TH'] = GNN_Classifier(nhid, nhid, n_tail_cls, dropout)
        self.expert_dict['TT'] = GNN_Classifier(nhid, nhid, n_tail_cls, dropout)
        
        # Students (Head Student & Tail Student)
        self.expert_dict['H'] = GNN_Classifier(nhid, nhid, n_head_cls, dropout)
        self.expert_dict['T'] = GNN_Classifier(nhid, nhid, n_tail_cls, dropout)

        self.dropout = dropout
        self.act = nn.ReLU()

    def get_embed(self, x, adj):
        return self.act(self.encoder(x, adj))

    def forward_og(self, x, adj):
        h = self.get_embed(x, adj)
        h = F.dropout(h, self.dropout, training=self.training)
        return self.classifier_og(h, adj)

# --- 主类 ---
class LTE4G(nn.Module):
    def __init__(self, config, dataset, logger):
        super(LTE4G, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # Hyperparams
        self.sep_degree = config.lte4g_sep_degree
        self.class_ratio = config.lte4g_class_ratio
        
        # Data & Adj
        self.idx_train = torch.tensor(dataset.train_idx, device=self.device)
        self.idx_val = torch.tensor(dataset.val_idx, device=self.device)
        self.idx_test = torch.tensor(dataset.test_idx, device=self.device)
        self.labels = dataset.y.to(self.device)
        
        self.adj_norm = self._preprocess_adj(dataset.adj)
        self.degrees = self._get_degrees(dataset.adj).to(self.device)
        
        # Splitting
        self._split_classes()
        self._split_samples()
        
        # Init Model
        self.model = LTE4G_Core(
            self.feat_dim, config.hidden_dim, self.num_classes, 
            config.dropout, self.sep_point
        ).to(self.device)
        
        self.final_pred = None

    def _get_degrees(self, adj):
        if sp.issparse(adj):
            degrees = np.array(adj.sum(1)).flatten()
        else:
            degrees = adj.sum(1).numpy()
        return torch.tensor(degrees, dtype=torch.float)

    def _preprocess_adj(self, adj):
        if not sp.issparse(adj):
            if torch.is_tensor(adj): adj = adj.cpu().numpy()
            adj = sp.csr_matrix(adj)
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
        return torch.sparse_coo_tensor(indices, values, shape).to(self.device)

    def _split_classes(self):
        # 1. 统计类别数量
        train_labels = self.labels[self.idx_train]
        class_counts = []
        for i in range(self.num_classes):
            count = (train_labels == i).sum().item()
            class_counts.append((i, count))
        # 2. 排序并划分 Head/Tail
        class_counts.sort(key=lambda x: x[1], reverse=True)
        n_head = int(self.num_classes * self.class_ratio)
        if n_head == 0: n_head = 1
        
        self.head_classes = [c for c, _ in class_counts[:n_head]]
        self.tail_classes = [c for c, _ in class_counts[n_head:]]
        self.sep_point = n_head
        
        # 3. 建立映射 (Head -> [0, k-1], Tail -> [k, N-1])
        # 这样方便 Experts 输出维度对齐
        self.old2new = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.new2old = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        
        new_idx = 0
        for c in self.head_classes:
            self.old2new[c] = new_idx
            self.new2old[new_idx] = c
            new_idx += 1
        for c in self.tail_classes:
            self.old2new[c] = new_idx
            self.new2old[new_idx] = c
            new_idx += 1
            
        self.mapped_labels = self.old2new[self.labels]

    def _split_samples(self):
        # 度数划分：大于阈值是 Head Degree (参照官方 utils: gap_head < gap_tail 等价于 degree > sep)
        is_head_deg = self.degrees > self.sep_degree 
        
        # 类别划分
        is_head_cls = self.mapped_labels < self.sep_point
        
        is_train = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        is_train[self.idx_train] = True
        
        self.idx_sets = {}
        self.idx_sets['HH'] = torch.nonzero(is_train & is_head_cls & is_head_deg, as_tuple=False).view(-1)
        self.idx_sets['HT'] = torch.nonzero(is_train & is_head_cls & (~is_head_deg), as_tuple=False).view(-1)
        self.idx_sets['TH'] = torch.nonzero(is_train & (~is_head_cls) & is_head_deg, as_tuple=False).view(-1)
        self.idx_sets['TT'] = torch.nonzero(is_train & (~is_head_cls) & (~is_head_deg), as_tuple=False).view(-1)

    def train(self, debug=False):
        features = self.dataset.x.to(self.device)
        
        # === Phase 1: Pre-training ===
        if self.logger: self.logger.info("LTE4G: Phase 1 - Pre-training Encoder...")
        opt_pre = optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.classifier_og.parameters()), 
            lr=self.config.lr, weight_decay=self.config.weight_decay
        )
        focal = FocalLoss(gamma=self.config.lte4g_gamma, alpha=self.config.lte4g_alpha)
        
        for epoch in range(self.config.epochs):
            self.model.train()
            opt_pre.zero_grad()
            logits = self.model.forward_og(features, self.adj_norm)
            loss = focal(logits[self.idx_train], self.labels[self.idx_train])
            loss.backward()
            opt_pre.step()
        
        # 获取 Embedding 用于后续阶段
        self.model.eval()
        with torch.no_grad():
            embed = self.model.get_embed(features, self.adj_norm).detach()
            
        # === Phase 2: Class Prototypes (用于 Inference) ===
        centroids = torch.zeros((self.num_classes, embed.shape[1]), device=self.device)
        for c in range(self.num_classes):
            nodes = self.idx_train[self.labels[self.idx_train] == c]
            if len(nodes) > 0:
                centroids[c] = embed[nodes].mean(dim=0)
            else:
                centroids[c] = embed.mean(dim=0) # Fallback

        # === Phase 3: Expert Training ===
        if self.logger: self.logger.info("LTE4G: Phase 3 - Training Experts...")
        expert_models = {}
        
        for sep in ['HH', 'HT', 'TH', 'TT']:
            train_idx = self.idx_sets[sep]
            # 跳过没有样本的专家
            if train_idx.numel() == 0:
                expert_models[sep] = None
                continue
                
            expert = self.model.expert_dict[sep]
            opt_exp = optim.Adam(expert.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
            
            # Label Mapping
            is_tail_expert = sep.startswith('T')
            targets = self.mapped_labels[train_idx]
            if is_tail_expert:
                targets = targets - self.sep_point
                
            for epoch in range(self.config.lte4g_expert_ep):
                expert.train()
                opt_exp.zero_grad()
                # Expert 输入是 Embedding
                out = expert(embed, self.adj_norm) 
                loss = F.cross_entropy(out[train_idx], targets)
                loss.backward()
                opt_exp.step()
            
            expert.eval()
            expert_models[sep] = expert

        # === Phase 4: Student Training (Distillation) ===
        if self.logger: self.logger.info("LTE4G: Phase 4 - Training Students (Distillation)...")
        
        # 4.1 准备数据：Head Student 用 HH+HT 数据，Tail Student 用 TH+TT 数据
        student_data = {
            'H': torch.cat([self.idx_sets['HH'], self.idx_sets['HT']]),
            'T': torch.cat([self.idx_sets['TH'], self.idx_sets['TT']])
        }
        
        student_models = {}
        T = self.config.lte4g_T # Temperature
        
        for sep in ['H', 'T']:
            student = self.model.expert_dict[sep]
            train_idx = student_data[sep]
            
            # 过滤掉空的 idx (可能 tensor 为空)
            if train_idx.numel() == 0:
                student_models[sep] = None
                continue

            opt_stu = optim.Adam(student.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
            
            # 获取对应的 Teachers
            teacher_h = expert_models.get(sep+'H') # e.g., HH
            teacher_t = expert_models.get(sep+'T') # e.g., HT
            
            idx_h = self.idx_sets[sep+'H']
            idx_t = self.idx_sets[sep+'T']
            
            # Targets
            is_tail_student = (sep == 'T')
            targets = self.mapped_labels[train_idx]
            if is_tail_student:
                targets = targets - self.sep_point

            for epoch in range(self.config.lte4g_curriculum_ep):
                student.train()
                opt_stu.zero_grad()
                out_student = student(embed, self.adj_norm)
                
                # 1. CE Loss
                loss_ce = F.cross_entropy(out_student[train_idx], targets)
                
                # 2. KD Loss (Curriculum)
                loss_kd = 0
                alpha = scheduler(epoch, self.config.lte4g_curriculum_ep) # 课程权重
                
                # Head Degree Teacher (HH/TH) -> Student
                if teacher_h is not None and idx_h.numel() > 0:
                    out_teacher = teacher_h(embed, self.adj_norm).detach()
                    loss_kd += alpha * F.kl_div(
                        F.log_softmax(out_student[idx_h] / T, dim=1),
                        F.softmax(out_teacher[idx_h] / T, dim=1),
                        reduction='mean'
                    ) * (T * T)
                
                # Tail Degree Teacher (HT/TT) -> Student
                if teacher_t is not None and idx_t.numel() > 0:
                    out_teacher = teacher_t(embed, self.adj_norm).detach()
                    loss_kd += (1 - alpha) * F.kl_div(
                        F.log_softmax(out_student[idx_t] / T, dim=1),
                        F.softmax(out_teacher[idx_t] / T, dim=1),
                        reduction='mean'
                    ) * (T * T)
                
                loss = loss_ce + loss_kd
                loss.backward()
                opt_stu.step()
                
            student.eval()
            student_models[sep] = student

        # === Phase 5: Inference ===
        # 基于原型分配测试节点
        sim = torch.mm(F.normalize(embed, p=2, dim=1), F.normalize(centroids, p=2, dim=1).t())
        most_sim_class = sim.argmax(dim=1)
        pred_mapped = self.old2new[most_sim_class]
        is_assigned_head = pred_mapped < self.sep_point
        
        final_logits = torch.zeros(self.num_nodes, self.num_classes, device=self.device)
        
        with torch.no_grad():
            # Head Student Output
            if student_models.get('H'):
                out_head = student_models['H'](embed, self.adj_norm)
                # Map back to full logits
                logits_head_full = torch.full_like(final_logits, -float('inf'))
                for i, c_old in enumerate(self.head_classes):
                    mapped_c = self.old2new[c_old]
                    logits_head_full[:, c_old] = out_head[:, mapped_c]
            else:
                logits_head_full = torch.full_like(final_logits, -float('inf'))

            # Tail Student Output
            if student_models.get('T'):
                out_tail = student_models['T'](embed, self.adj_norm)
                logits_tail_full = torch.full_like(final_logits, -float('inf'))
                for i, c_old in enumerate(self.tail_classes):
                    mapped_c = self.old2new[c_old]
                    idx_in_student = mapped_c - self.sep_point
                    logits_tail_full[:, c_old] = out_tail[:, idx_in_student]
            else:
                logits_tail_full = torch.full_like(final_logits, -float('inf'))

            # Combine
            final_logits[is_assigned_head] = logits_head_full[is_assigned_head]
            final_logits[~is_assigned_head] = logits_tail_full[~is_assigned_head]
            
            self.final_pred = final_logits

        if self.logger: self.logger.info("LTE4G Training & Inference Finished.")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
        test_acc = accuracy(self.final_pred[self.idx_test], self.labels[self.idx_test])
        if self.logger:
            self.logger.info(f"LTE4G Test Accuracy: {test_acc:.2f}%")
        return test_acc
