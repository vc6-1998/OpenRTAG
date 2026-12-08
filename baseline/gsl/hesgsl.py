import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
import scipy.sparse as sp
import math

from backbone.gcn import GCN
from utils.utils import EdgeStructure, normalize_dense, symmetry, accuracy
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

# --- Helper Functions ---

def get_random_mask(features, ratio, device):
    """
    生成特征掩码 (Robust Version)
    简单的伯努利采样：以 ratio 的概率将特征掩码置为 1 (即该位置被破坏/遮挡)
    """
    # 确保概率在 [0, 1] 之间
    ratio = min(max(ratio, 0.0), 1.0)
    
    # 生成与特征相同形状的概率矩阵
    probs = torch.full(features.shape, ratio, device=device)
    
    # 采样
    mask = torch.bernoulli(probs)
    return mask

def get_knn_adj(adj, k):
    """
    对 Dense Adj 进行 Top-K 稀疏化
    """
    if k >= adj.shape[1]:
        return adj
    
    # 每一行取 TopK
    vals, inds = torch.topk(adj, k, dim=1)
    
    # 构建 Mask
    mask = torch.zeros_like(adj)
    mask.scatter_(1, inds, 1)
    
    # 保留 TopK 的值 (HES-GSL 逻辑)
    return adj * mask

# --- Model Components ---

class GraphGenerator(nn.Module):
    """
    MLP Based Graph Generator: Features -> MLP -> Cosine -> TopK
    """
    def __init__(self, in_dim, hid_dim, k):
        super(GraphGenerator, self).__init__()
        self.k = k
        self.layers = nn.ModuleList()
        # 简单的两层 MLP
        self.layers.append(nn.Linear(in_dim, hid_dim))
        self.layers.append(nn.Linear(hid_dim, in_dim)) 
        
        # 初始化为单位阵，利于训练稳定 (Identity Initialization)
        for layer in self.layers:
            nn.init.eye_(layer.weight)

    def forward(self, h):
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = F.relu(h)
        
        # Cosine Similarity
        h_norm = F.normalize(h, dim=1, p=2)
        adj = torch.mm(h_norm, h_norm.t())
        
        # Top-K Sparsification & ReLU
        adj = get_knn_adj(adj, self.k)
        adj = F.relu(adj) # 保证非负
        
        return adj

class HESGSL(nn.Module):
    def __init__(self, config, dataset, logger):
        super(HESGSL, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # Parameters
        self.lr_cla = config.lr
        self.lr_dae = config.hesgsl_lr_dae
        self.weight_decay = config.weight_decay
        
        self.hid_dim_dae = config.hesgsl_hid_dim_dae
        self.hid_dim_cla = config.hidden_dim
        self.dropout_cla = config.dropout
        self.dropout_adj = config.hesgsl_dropout_adj
        
        self.k = config.hesgsl_k
        self.ratio = config.hesgsl_ratio # masking ratio
        
        self.alpha = config.hesgsl_alpha # DAE loss weight
        self.beta = config.hesgsl_beta   # HES loss weight
        self.num_hop = config.hesgsl_num_hop 
        
        self.epochs_pre = config.hesgsl_epochs_pre
        self.epochs_hom = config.hesgsl_epochs_hom
        self.total_epochs = getattr(config, "method_epochs", config.epochs)
        
        # 1. Graph Generator
        # 经验值: hidden dim 设为 sqrt(feat_dim * feat_dim) 即 feat_dim
        # 为了更灵活，这里使用 config 中的 dae hidden dim 作为中间层
        mlp_hid = self.feat_dim 
        self.graph_gen = GraphGenerator(self.feat_dim, mlp_hid, self.k).to(self.device)
        
        # 2. DAE Model (GCN for Feature Reconstruction)
        # Input: feat, Output: feat (reconstruction)
        self.model_dae = GCN(in_feats=self.feat_dim, 
                             hidden_feats=self.hid_dim_dae, 
                             num_classes=self.feat_dim, 
                             dropout_rate=self.dropout_cla).to(self.device)
        
        # 3. CLA Model (GCN for Classification)
        self.model_cla = GCN(in_feats=self.feat_dim, 
                             hidden_feats=self.hid_dim_cla, 
                             num_classes=self.num_classes, 
                             dropout_rate=self.dropout_cla).to(self.device)
        
        self.adj_dropout = nn.Dropout(self.dropout_adj)
        
        # Optimizers
        self.opt_dae = optim.Adam(
            list(self.model_dae.parameters()) + list(self.graph_gen.parameters()), 
            lr=self.lr_dae, weight_decay=0.0
        )
        self.opt_cla = optim.Adam(self.model_cla.parameters(), lr=self.lr_cla, weight_decay=self.weight_decay)
        
        self.purified_data = None

    def get_adj(self, features):
        """生成并归一化的邻接矩阵"""
        adj = self.graph_gen(features)
        adj = (adj + adj.t()) / 2 # 对称化
        # 归一化 (D^-0.5 A D^-0.5)
        adj_norm = normalize_dense(adj, add_loop=True)
        return adj_norm, adj

    def get_loss_hes(self, adj_norm, logits, labels, train_mask):
        """
        Homophily-Enhanced Self-supervision Loss
        """
        # 1. Initial Label Distribution Y^(0)
        preds_curr = F.softmax(logits, dim=1)
        pseudo_labels = torch.argmax(logits, dim=1)
        y_init = torch.zeros_like(preds_curr)
        
        # Train Nodes: GT
        y_init[train_mask] = F.one_hot(labels[train_mask], self.num_classes).float()
        
        # Unlabeled Nodes: Hard Pseudo Labels
        not_train_mask = ~train_mask
        y_init[not_train_mask] = F.one_hot(pseudo_labels[not_train_mask], self.num_classes).float()
        
        # 2. Label Propagation: Y^(s) = A * Y^(s-1)
        # Detach y_init so we don't backprop through the classifier here, only through A
        y_prop = y_init.detach()
        for _ in range(self.num_hop):
            y_prop = torch.mm(adj_norm, y_prop)
        
        # 3. Sharpening (Target Distribution)
        y_target = y_prop / (y_prop.sum(dim=1, keepdim=True) + 1e-12)
        
        # 4. KL Divergence
        # Input should be log-probabilities
        # We want Initial distribution (which reflects current graph structure connectivity implicitly?)
        # Actually HES-GSL minimizes KL(Q || P) where Q is propagated (smoothed) and P is initial.
        # But Eq(14) says: sum y^(S) * log (y^(S) / y^(0))
        # This is KL(y^(S) || y^(0)). 
        # y^(S) is derived from A. y^(0) is fixed (detached).
        # Wait, if y^(0) is detached and A is in y^(S), then we optimize A to make y^(S) close to y^(0)?
        # Actually, usually y^(S) is the target (smoothed, high homophily), and we want y^(0) (predictions) to match it?
        # Let's follow the code logic: usually we want the graph to propagate labels such that they match the high-confidence labels.
        
        # In the provided code snippet:
        # loss_hom = F.kl_div(q_dist, preds)
        # q_dist is log_softmax(propagated), preds is initial.
        # So it optimizes A (in q_dist) to match Initial.
        
        y_prop_log = torch.log(y_target + 1e-12)
        loss_hes = F.kl_div(y_prop_log, y_init.detach(), reduction='batchmean')
        
        return loss_hes

    def train(self, debug=False):
        features = self.dataset.x.to(self.device)
        labels = self.dataset.y.to(self.device)
        
        # 处理 train mask
        train_idx = self.dataset.train_idx
        train_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        train_mask[train_idx] = True

        final_adj_raw = None

        if self.logger:
            self.logger.info("Starting HES-GSL Training...")

        for epoch in range(self.total_epochs):
            self.model_dae.train()
            self.model_cla.train()
            self.graph_gen.train()
            
            self.opt_dae.zero_grad()
            self.opt_cla.zero_grad()
            
            # 1. Generate Graph
            adj_norm, adj_raw = self.get_adj(features)
            final_adj_raw = adj_raw.detach()
            
            # Adj Dropout
            adj_dropped = self.adj_dropout(adj_norm)
            
            # 2. Denoising Autoencoder (DAE)
            # 生成掩码 (Robust Version)
            mask = get_random_mask(features, self.ratio, self.device)
            noisy_features = features * (1 - mask)
            
            # 重构
            recon_features = self.model_dae(noisy_features, adj_dropped)
            
            # DAE Loss: 只在 mask=1 的位置计算
            if mask.sum() > 0:
                loss_dae = F.mse_loss(recon_features[mask == 1], features[mask == 1])
            else:
                loss_dae = torch.tensor(0.0, device=self.device)
            
            # 3. Classification
            logits = self.model_cla(features, adj_dropped)
            loss_cla = F.cross_entropy(logits[train_idx], labels[train_idx])
            
            # 4. HES Loss
            if epoch >= self.epochs_pre + self.epochs_hom:
                loss_hes = self.get_loss_hes(adj_norm, logits, labels, train_mask)
            else:
                loss_hes = torch.tensor(0.0, device=self.device)
            
            # Total Loss
            if epoch < self.epochs_pre:
                loss = loss_dae # Pretrain phase
            else:
                loss = loss_cla + self.alpha * loss_dae + self.beta * loss_hes
            
            loss.backward()
            self.opt_dae.step()
            if epoch >= self.epochs_pre:
                self.opt_cla.step()
            
            if debug and epoch % 10 == 0 and self.logger:
                acc_train = accuracy(logits[train_idx], labels[train_idx])
                self.logger.info(f"Epoch {epoch}: Loss {loss.item():.4f} (DAE:{loss_dae.item():.4f}) | Train Acc: {acc_train:.2f}")

        # --- Post-process for Evaluation ---
        self.purified_data = deepcopy(self.dataset)
        
        # Adj (CSR)
        adj_np = final_adj_raw.cpu().numpy()
        self.purified_data.adj = sp.csr_matrix(adj_np)
        
        # Edge Index (Sparse)
        # 虽然已经是 TopK，但转为 COO 格式以便 GAT/SAGE 使用
        rows, cols = torch.nonzero(final_adj_raw, as_tuple=True)
        self.purified_data.edge = EdgeStructure(rows.cpu(), cols.cpu())
        
        if self.logger: self.logger.info("HES-GSL Training Finished.")

    def evaluation(self, task_type=None, backbone_type=None):
        if self.purified_data is None:
            raise RuntimeError("Run .train() first.")
        
        task_type = task_type or self.config.task
        backbone_type = backbone_type or self.config.backbone
            
        if task_type == 'node_classification':
            return node_classification_task(
                data=self.purified_data,
                logger=self.logger,
                device=self.device,
                hidden_dim=self.config.hidden_dim,
                gnn_type=backbone_type,
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
                epochs=self.config.epochs,
                dropout=self.config.dropout,
                imbtype=self.config.data_type,
                debug=self.config.debug
            )
        elif task_type == 'node_clustering':
            return node_clustering_task(
                data=self.purified_data,
                logger=self.logger,
                device=self.device,
                hidden_dim=self.config.hidden_dim,
                gnn_type=backbone_type,
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
                epochs=self.config.epochs,
                dropout=self.config.dropout,
                imbtype=self.config.data_type,
                debug=self.config.debug
            )
        elif task_type == 'link_prediction':
            return link_prediction_task(
                data=self.purified_data,
                logger=self.logger,
                device=self.device,
                hidden_dim=self.config.hidden_dim,
                gnn_type=backbone_type,
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
                epochs=self.config.epochs,
                dropout=self.config.dropout,
                debug=self.config.debug
            )
        else:
            raise NotImplementedError(f"Task type {task_type} is not supported.")
