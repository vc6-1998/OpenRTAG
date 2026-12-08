import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
import scipy.sparse as sp

from utils.utils import EdgeStructure,get_feat_mask,split_batch
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

from utils.encoder import GCNEncoder
from utils.metric import FGP
from utils.functional import normalize, symmetry
from utils.graphlearner import AttLearner

class GraphEncoder_CL(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim, proj_dim, dropout):
        super(GraphEncoder_CL, self).__init__()
        self.model = GCNEncoder(nfeat=in_dim, nhid=hidden_dim, nclass=emb_dim, n_layers=2, dropout=dropout)
        self.proj_head = nn.Sequential(
            nn.Linear(emb_dim, proj_dim), 
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x, Adj_):
        x = self.model(x, Adj_)
        z = self.proj_head(x)
        return z, x

class GCL(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim, proj_dim, dropout, dropout_adj):
        super(GCL, self).__init__()
        self.encoder = GraphEncoder_CL(in_dim, hidden_dim, emb_dim, proj_dim, dropout)
        self.dropout_adj = dropout_adj

    def forward(self, x, Adj_):
        Adj = F.dropout(Adj_, p=self.dropout_adj, training=self.training)
        z, embedding = self.encoder(x, Adj)
        return z, embedding

    @staticmethod
    def calc_loss(x, x_aug, temperature=0.2):
        batch_size, _ = x.size()
        x_abs = x.norm(dim=1)
        x_aug_abs = x_aug.norm(dim=1)
        sim_matrix = torch.einsum('ik,jk->ij', x, x_aug) / (torch.einsum('i,j->ij', x_abs, x_aug_abs) + 1e-8)
        sim_matrix = torch.exp(sim_matrix / temperature)
        pos_sim = sim_matrix[range(batch_size), range(batch_size)]
        loss_0 = pos_sim / (sim_matrix.sum(dim=0) - pos_sim + 1e-8)
        loss_1 = pos_sim / (sim_matrix.sum(dim=1) - pos_sim + 1e-8)
        loss_0 = - torch.log(loss_0 + 1e-8).mean()
        loss_1 = - torch.log(loss_1 + 1e-8).mean()
        return (loss_0 + loss_1) / 2.0


class SUBLIME(nn.Module):
    def __init__(self, config, dataset, logger):
        super(SUBLIME, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_nodes = dataset.num_node

        # 优先读取 method.* 的别名，避免与 downstream.* 重名。
        self.epochs = getattr(config, "method_epochs", config.epochs)
        self.lr_gcl = config.lr_gcl
        self.dropout = config.dropout
        self.dropout_adj = config.dropout_adj
        self.hidden_dim = getattr(config, "method_hidden_dim", config.hidden_dim)
        self.emb_dim = config.emb_dim
        self.proj_dim = config.proj_dim
        self.tau = config.tau
        self.c = config.c
        self.k = config.k
        self.mask_rate_anchor = config.mask_rate_anchor
        self.mask_rate_learner = config.mask_rate_learner
        self.contrast_batch_size = config.contrast_batch_size
        self.type_learner = config.type_learner
        self.activation_learner = config.activation_learner
        
        # 1. 准备 Anchor Graph
        adj_dense = torch.FloatTensor(self.dataset.adj.todense())
        self.anchor_adj_raw = symmetry(adj_dense)
        
        # 2. 初始化 Graph Learner
        if self.type_learner == 'fgp':
            self.graph_learner = FGP(self.num_nodes)
            # utils.metric.FGP 需要 reset_parameters
            self.graph_learner.reset_parameters(self.dataset.x.cpu(), self.k, 'cosine', 6)
        elif self.type_learner == 'att':
            self.graph_learner = AttLearner(2, self.feat_dim, self.k, 6, False, self.activation_learner)
        else:
            raise ValueError(f"Unknown SUBLIME learner {self.type_learner!r}. Expected 'att' or 'fgp'.")
            
        self.graph_learner = self.graph_learner.to(self.device)
        
        # 3. 初始化 Contrastive Model
        self.model = GCL(self.feat_dim, self.hidden_dim, self.emb_dim, self.proj_dim, 
                         self.dropout, self.dropout_adj).to(self.device)
        
        self.purified_data = None

    def loss_gcl(self, model, graph_learner, features, anchor_adj):
        features = features.to(self.device)
        
        if self.mask_rate_anchor:
            mask_v1 = get_feat_mask(features, self.mask_rate_anchor)
            features_v1 = features * (1 - mask_v1)
        else:
            features_v1 = features

        z1, _ = model(features_v1, anchor_adj)

        if self.mask_rate_learner:
            mask_v2 = get_feat_mask(features, self.mask_rate_learner)
            features_v2 = features * (1 - mask_v2)
        else:
            features_v2 = features

        learned_adj = graph_learner(features)
        learned_adj = symmetry(learned_adj)
        learned_adj = normalize(learned_adj, style='symmetric', add_loop=False)

        z2, _ = model(features_v2, learned_adj)

        if self.contrast_batch_size > 0:
            node_idxs = list(range(features.shape[0]))
            batches = split_batch(node_idxs, self.contrast_batch_size)
            loss = 0
            for batch in batches:
                weight = len(batch) / features.shape[0]
                loss += model.calc_loss(z1[batch], z2[batch]) * weight
        else:
            loss = model.calc_loss(z1, z2)

        return loss, learned_adj

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting SUBLIME Structure Learning...")
        
        optimizer_cl = optim.Adam(self.model.parameters(), lr=self.lr_gcl)
        optimizer_learner = optim.Adam(self.graph_learner.parameters(), lr=self.lr_gcl)
        
        anchor_adj = normalize(self.anchor_adj_raw, style='symmetric', add_loop=False).to(self.device)
        
        final_adj = None
        for epoch in range(self.epochs):
            self.model.train()
            self.graph_learner.train()

            loss, Adj = self.loss_gcl(self.model, self.graph_learner, self.dataset.x, anchor_adj)

            optimizer_cl.zero_grad()
            optimizer_learner.zero_grad()
            loss.backward()
            optimizer_cl.step()
            optimizer_learner.step()

            if (1 - self.tau) > 1e-6 and (self.c == 0 or epoch % self.c == 0):
                anchor_adj = anchor_adj * self.tau + Adj.detach() * (1 - self.tau)
            
            final_adj = Adj.detach()

            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: CL Loss {loss.item():.4f}")

        # Post-process
        self.purified_data = deepcopy(self.dataset)
        adj_np = final_adj.cpu().numpy()
        self.purified_data.adj = sp.csr_matrix(adj_np)
        
        # Edge Index (KNN Sparsification for GAT/SAGE)
        # Using utils.transform.KNN to keep Top-K
        from utils.transform import KNN
        knn_op = KNN(self.k, sparse_out=False)
        final_adj_sparse = knn_op(adj=final_adj)
        
        rows, cols = torch.nonzero(final_adj_sparse, as_tuple=True)
        self.purified_data.edge = EdgeStructure(rows.cpu(), cols.cpu())
        
        if self.logger: self.logger.info("SUBLIME Structure Learning Finished.")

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
