import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from copy import deepcopy

# Benchmark 通用
from backbone.gcn import GCN
from utils.utils import accuracy, EdgeStructure
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

# --- 辅助函数: PPR 计算 (From cal.py) ---
def compute_ppr_and_gpr(edge_index, num_nodes, labels, train_idx, pr_prob, device):
    """
    计算 Personalized PageRank (PPR) 和 Global PageRank (GPR) 矩阵
    注意：这是 Dense 计算，O(N^3)，大图慎用。
    """
    def index2dense(edge_index, num_nodes):
        A = torch.zeros((num_nodes, num_nodes), device=edge_index.device)
        A[edge_index[0], edge_index[1]] = 1
        return A

    # 准备数据
    labels = labels.to(device)
    train_index = torch.tensor(train_idx, device=device, dtype=torch.long)
    num_classes = labels.max().item() + 1
    
    train_nodes_per_class = []
    for cls in range(num_classes):
        class_train_nodes = train_index[labels[train_index] == cls].tolist()
        train_nodes_per_class.append(class_train_nodes)

    # 归一化邻接矩阵 (A_hat)
    A = index2dense(edge_index, num_nodes)
    A_hat = A + torch.eye(num_nodes, device=device)  
    D_sum = torch.sum(A_hat, dim=1)
    D_inv_sqrt = torch.pow(D_sum, -0.5)
    D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.
    D = torch.diag(D_inv_sqrt)
    A_hat = torch.mm(torch.mm(D, A_hat), D)  

    # 计算 PPR: (I - (1-alpha)A)^-1
    I = torch.eye(num_nodes, device=device)
    try:
        PPR = pr_prob * ((I - (1 - pr_prob) * A_hat).inverse())
    except RuntimeError:
        # Fallback for singular matrix or OOM
        PPR = torch.eye(num_nodes, device=device)

    # 计算 GPR (Class-level influence)
    gpr_matrix = []
    for class_nodes in train_nodes_per_class:
        if len(class_nodes) > 0:
            class_nodes_tensor = torch.tensor(class_nodes, device=device, dtype=torch.long)
            class_ppr = PPR[class_nodes_tensor] 
            class_gpr = torch.mean(class_ppr, dim=0).squeeze()
        else:
            class_gpr = torch.zeros(num_nodes, device=device)
        gpr_matrix.append(class_gpr)

    GPR = torch.stack(gpr_matrix, dim=0).transpose(0, 1) 

    return PPR, GPR

def index2adj_bool(edge_index, nnode):
    """From util.py"""
    indx = edge_index.cpu().numpy()
    adj = np.zeros((nnode, nnode), dtype=bool)
    adj[(indx[0], indx[1])] = 1
    # 保持在 CPU，这也是原代码的逻辑，否则 huge memory
    new_adj = torch.from_numpy(adj)
    return new_adj

# --- 核心 Loss: ELossFN (From myloss.py) ---
class ELossFN(nn.Module):
    def __init__(self, num_classes, num_nodes, adj_matrix, global_effect_matrix,
                 global_perclass_mean_effect_matrix, train_mask, device,
                 beta=0.5, gamma=1, per=1e-3):
        super(ELossFN, self).__init__()

        self.num_classes = num_classes
        self.gamma = gamma
        self.beta = beta
        self.mask = train_mask
        self.sceloss = nn.CrossEntropyLoss()
        self.per = per
        self.device = device
        self.adj_matrix = adj_matrix # Bool Tensor (CPU usually)

        # Global matrices
        self.global_effect_matrix = global_effect_matrix # PPR
        self.global_perclass_mean_effect_matrix = global_perclass_mean_effect_matrix # GPR

        # Creating self adjacency matrix (BOOL)
        # adj_matrix is bool, so diagonal is diag.
        # Logic from original: 
        # hou = torch.diag(torch.diagonal(adj_matrix)) 
        # qian = adj_matrix ^ hou (removes diagonal)
        # self.adj_self_matrix = qian | I (adds diagonal back)
        # 简化：adj_matrix 本身如果含自环就不用动，如果不含就加。
        # 原代码逻辑比较绕，我们直接构建一个带自环的 Bool 矩阵
        I_mat = torch.eye(num_nodes, dtype=torch.bool)
        self.adj_self_matrix = adj_matrix | I_mat

    def nonzero_tuple(self, inp):
        return tuple(inp.nonzero(as_tuple=True))   
    
    def forward(self, preds, labels, mask):
        # 移到 Device
        adj_self = self.adj_self_matrix.to(self.device)
        adj = self.adj_matrix.to(self.device)
        
        mask_tensor = mask.clone().detach().bool()

        # 只取 Training 节点
        pred = preds[mask_tensor]
        label = labels[mask_tensor]

        # One-hot
        Y = F.one_hot(label, num_classes=self.num_classes).float()
        N = Y.sum(dim=0) # 每个类的样本数

        # Base Loss (CE)
        loss = self.sceloss(preds[mask_tensor], labels[mask_tensor])
        
        # Pairwise Loss Calculation
        # 这部分计算量极大，是 TOPOAUC 的核心
        for i in range(self.num_classes):  
            for j in range(self.num_classes):
                if i == j: continue
                if N[i] == 0 or N[j] == 0: continue

                # 取出 i 类和 j 类的预测分 (针对 i 类)
                # i_pred_pos: i 类节点在 i 类上的预测分 (Positive)
                # i_pred_neg: j 类节点在 i 类上的预测分 (Negative)
                i_pred_pos = pred[Y[:, i].bool(), i]
                i_pred_neg = pred[Y[:, j].bool(), i]

                if i_pred_pos.numel() == 0 or i_pred_neg.numel() == 0: continue

                # Expand to Pairwise: (Ni, Nj)
                i_pred_pos_expand = i_pred_pos.unsqueeze(1).expand(-1, i_pred_neg.size(0))
                i_pred_pos_sub_neg = i_pred_pos_expand - i_pred_neg

                # Exp Loss component
                ij_loss = torch.exp(-self.gamma * i_pred_pos_sub_neg)

                # Topology Awareness (Neighborhood Overlap)
                i_indices = Y[:, i].nonzero(as_tuple=True)[0]
                j_indices = Y[:, j].nonzero(as_tuple=True)[0]

                # 获取这些节点在全图的邻接行 (Row Extraction)
                # mask_tensor 映射回全图索引
                full_indices = torch.nonzero(mask_tensor).squeeze()
                
                real_i_indices = full_indices[i_indices]
                real_j_indices = full_indices[j_indices]
                
                i_adj = adj[real_i_indices]       # (Ni, N_all)
                j_adj = adj[real_j_indices]       # (Nj, N_all)
                j_self_adj = adj_self[real_j_indices]

                # Expand for pairwise logic (XOR, AND)
                # (Ni, Nj, N_all)
                i_adj_exp = i_adj.unsqueeze(1).expand(-1, j_adj.size(0), -1)
                
                # sub_ner: i 有 但 j 没有 (Exclusive)
                sub_ner = torch.logical_xor(i_adj_exp, torch.logical_and(i_adj_exp, j_self_adj))
                # inter_ner: i 和 j 共有 (Shared)
                inter_ner = torch.logical_and(i_adj_exp, j_adj)

                # Count nonzero (Support size)
                # 原始代码使用了 sparse tensor 来计算 sum，这里简化为 sum(-1)
                # V_sub = |N(i) \ N(j)|
                V_sub = sub_ner.sum(dim=-1).float()
                # V_inter = |N(i) cap N(j)|
                V_inter = inter_ner.sum(dim=-1).float()

                # Calculate Topology Weight v_i
                vl_i = torch.sigmoid((1 + V_sub) / (1 + V_inter))
                v_i = 1 - vl_i # 越容易混淆 (共享多)，权重越小？或者反之

                # Weighted Loss
                ij_loss = ij_loss * v_i
                
                # Normalize by class size
                loss += ij_loss.sum() * (1 / (N[i] * N[j])) * self.per

        return loss

# --- 主类 TOPOAUC ---
class TOPOAUC(nn.Module):
    def __init__(self, config, dataset, logger):
        super(TOPOAUC, self).__init__()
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
        
        # TOPOAUC Params
        self.pagerank_prob = config.topoauc_pagerank_prob
        self.beta = config.topoauc_beta
        self.gamma = config.topoauc_gamma
        self.per = config.topoauc_per

        # 1. 计算 PPR 和 GPR (一次性)
        if self.logger: self.logger.info("TOPOAUC: Computing PPR matrix (this may take time)...")
        edge_index = self._get_edge_index()
        self.ppr, self.gpr = compute_ppr_and_gpr(
            edge_index, self.num_nodes, dataset.y, dataset.train_idx, 
            self.pagerank_prob, self.device
        )
        
        # 2. 准备 Adjacency Bool Matrix (for Loss)
        self.adj_bool = index2adj_bool(edge_index.cpu(), self.num_nodes)
        
        # 3. 初始化 Loss Module
        train_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        train_mask[dataset.train_idx] = True
        
        self.criterion = ELossFN(
            num_classes=self.num_classes,
            num_nodes=self.num_nodes,
            adj_matrix=self.adj_bool,
            global_effect_matrix=self.ppr, # 实际上 ELossFN 里只用了切片，但原代码传了整个
            global_perclass_mean_effect_matrix=self.gpr,
            train_mask=train_mask,
            device=self.device,
            beta=self.beta,
            gamma=self.gamma,
            per=self.per
        )

        # 4. 初始化 GCN
        self.model = GCN(
            in_feats=self.feat_dim, 
            hidden_feats=config.hidden_dim, 
            num_classes=self.num_classes, 
            dropout_rate=self.dropout
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        self.final_pred = None
        self.best_test_acc = 0.0

    def _get_edge_index(self):
        if hasattr(self.dataset, 'edge_index') and self.dataset.edge_index is not None:
            return self.dataset.edge_index
        if sp.issparse(self.dataset.adj):
            coo = self.dataset.adj.tocoo()
            row = torch.from_numpy(coo.row)
            col = torch.from_numpy(coo.col)
            return torch.stack([row, col], dim=0).long().to(self.device)
        return torch.tensor([]).to(self.device)

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting TOPOAUC Training...")
        
        features = self.dataset.x.to(self.device)
        labels = self.dataset.y.to(self.device)
        
        # GCN 预处理
        self.model.preprocess(self.dataset.adj, features)
        
        best_val = 0
        train_mask = self.criterion.mask.to(self.device)
        
        for epoch in range(self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            
            # Forward
            logits = self.model.model_forward(None, self.device)
            # Softmax for Loss
            probs = F.softmax(logits, dim=-1)
            
            # Custom Loss
            loss = self.criterion(probs, labels, train_mask)
            
            loss.backward()
            self.optimizer.step()
            
            # Validation
            with torch.no_grad():
                self.model.eval()
                val_logits = self.model.model_forward(None, self.device)
                val_acc = accuracy(val_logits[self.dataset.val_idx], labels[self.dataset.val_idx])
                test_acc = accuracy(val_logits[self.dataset.test_idx], labels[self.dataset.test_idx])
                
                if val_acc > best_val:
                    best_val = val_acc
                    self.best_test_acc = test_acc
                    self.final_pred = val_logits
            
            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: Loss {loss.item():.4f} | Val: {val_acc:.2f}")

        if self.logger: 
            self.logger.info(f"TOPOAUC Training Finished. Best Test Acc: {self.best_test_acc:.2f}")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
        return self.best_test_acc
