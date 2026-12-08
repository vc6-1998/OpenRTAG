import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
import copy
from copy import deepcopy
from sklearn.metrics.pairwise import cosine_similarity

from utils.utils import (scipy_sparse_to_sparse_tensor,EdgeStructure, dropedge_jaccard, 
    dropedge_cosine, aug_random_edge)
from utils.functional import normalize_sp_matrix
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task


def preprocess_adj(features, adj, threshold=0.03, jaccard=True):
    """
    调用 utils 中的基础剪枝函数对图进行处理
    """
    if not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    
    adj_triu = sp.triu(adj, format='csr')
    data = adj_triu.data.copy()
    indptr = adj_triu.indptr
    indices = adj_triu.indices

    if sp.issparse(features):
        features = features.todense().A 
    elif torch.is_tensor(features):
        features = features.cpu().numpy()

    if jaccard:
        dropedge_jaccard(data, indptr, indices, features, threshold=threshold)
    else:
        dropedge_cosine(data, indptr, indices, features, threshold=threshold)

    adj_triu.data = data
    adj_triu.eliminate_zeros()
    
    modified_adj = adj_triu + adj_triu.transpose()
    return modified_adj

def get_reliable_neighbors(adj, features, k, degree_threshold, device):
    """
    STABLE 特有的后处理：为高度节点补充相似邻居
    """
    degree = adj.sum(dim=1)
    degree_mask = degree > degree_threshold
    
    sim = cosine_similarity(features.cpu().numpy())
    sim = torch.FloatTensor(sim).to(device)
    
    # 仅保留高度节点的相似度计算
    sim[:, ~degree_mask] = 0
    
    _, top_k_indices = sim.topk(k=k, dim=1)
    
    for i in range(adj.shape[0]):
        neighs = top_k_indices[i]
        adj[i, neighs] = 1
        adj[neighs, i] = 1 
        adj[i, i] = 0
        
    return adj


class GCN_DGI(nn.Module):
    def __init__(self, in_ft, out_ft, act, bias=True):
        super(GCN_DGI, self).__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.act = nn.PReLU() if act == 'prelu' else act
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)
        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq, adj):
        seq_fts = self.fc(seq)
        if adj.is_sparse:
            out = torch.unsqueeze(torch.spmm(adj, torch.squeeze(seq_fts, 0)), 0)
        else:
            out = torch.unsqueeze(torch.mm(adj, torch.squeeze(seq_fts, 0)), 0)
        if self.bias is not None:
            out += self.bias
        return self.act(out)

class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()
    def forward(self, seq):
        return torch.mean(seq, 1)

class Discriminator(nn.Module):
    def __init__(self, n_h):
        super(Discriminator, self).__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)
        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Bilinear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi):
        c_x = torch.unsqueeze(c, 1)
        c_x = c_x.expand_as(h_pl)
        tmp = self.f_k(h_pl, c_x)
        sc_1 = torch.squeeze(tmp, 2)
        sc_2 = torch.squeeze(self.f_k(h_mi, c_x), 2)
        return torch.cat((sc_1, sc_2), 1)

class DGI(nn.Module):
    def __init__(self, n_in, n_h, activation):
        super(DGI, self).__init__()
        self.gcn = GCN_DGI(n_in, n_h, activation)
        self.read = AvgReadout()
        self.sigm = nn.Sigmoid()
        self.disc = Discriminator(n_h)

    def forward(self, seq1, seq2, adj, aug_adj1, aug_adj2):
        h_0 = self.gcn(seq1, adj)
        h_1 = self.gcn(seq1, aug_adj1)
        h_3 = self.gcn(seq1, aug_adj2)
        c_1 = self.read(h_1)
        c_1 = self.sigm(c_1)
        c_3 = self.read(h_3)
        c_3 = self.sigm(c_3)
        h_2 = self.gcn(seq2, adj)
        ret1 = self.disc(c_1, h_0, h_2)
        ret2 = self.disc(c_3, h_0, h_2)
        return ret1 + ret2

    def embed(self, seq, adj):
        h_1 = self.gcn(seq, adj)
        return h_1.detach()


class STABLE(nn.Module):
    def __init__(self, config, dataset, logger):
        super(STABLE, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_nodes = dataset.num_node
        
        self.lr_pre = config.stable_lr_pre
        self.weight_decay_pre = config.stable_weight_decay_pre
        self.pretrain_epochs = config.stable_pretrain_epochs
        self.pretrain_patience = config.stable_pretrain_patience
        
        self.recover_percent = config.stable_recover_percent
        self.beta = config.stable_beta
        self.n_embed = config.stable_n_embed
        
        self.threshold_jt = config.stable_jt
        self.threshold_cos = config.stable_cos
        self.k = config.stable_k
        self.degree_threshold = config.stable_degree_threshold
        
        self.purified_data = None
        self.model = DGI(self.feat_dim, self.n_embed, 'prelu').to(self.device)

    def _pretrain(self, processed_adj):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr_pre, weight_decay=self.weight_decay_pre)
        
        adj_delete = self.dataset.adj - processed_adj

        aug_adj1 = aug_random_edge(processed_adj, adj_delete=adj_delete, recover_percent=self.recover_percent)
        aug_adj2 = aug_random_edge(processed_adj, adj_delete=adj_delete, recover_percent=self.recover_percent)
        
        sp_adj = normalize_sp_matrix(processed_adj + (sp.eye(self.num_nodes) * self.beta))
        sp_aug_adj1 = normalize_sp_matrix(aug_adj1 + (sp.eye(self.num_nodes) * self.beta))
        sp_aug_adj2 = normalize_sp_matrix(aug_adj2 + (sp.eye(self.num_nodes) * self.beta))
        
        sp_adj = scipy_sparse_to_sparse_tensor(sp_adj).to(self.device)
        sp_aug_adj1 = scipy_sparse_to_sparse_tensor(sp_aug_adj1).to(self.device)
        sp_aug_adj2 = scipy_sparse_to_sparse_tensor(sp_aug_adj2).to(self.device)
        
        features = self.dataset.x.to(self.device)
        b_xent = nn.BCEWithLogitsLoss()
        
        best = 1e9
        wait = 0
        best_weights = None
        
        if self.logger:
            self.logger.info(f"STABLE: Starting Contrastive Pre-training...")

        for epoch in range(self.pretrain_epochs):
            self.model.train()
            optimizer.zero_grad()
            
            idx = np.random.permutation(self.num_nodes)
            shuf_fts = features.unsqueeze(0)[:, idx, :]
            
            lbl_1 = torch.ones(1, self.num_nodes)
            lbl_2 = torch.zeros(1, self.num_nodes)
            lbl = torch.cat((lbl_1, lbl_2), 1).to(self.device)
            
            logits = self.model(features.unsqueeze(0), shuf_fts, sp_adj, sp_aug_adj1, sp_aug_adj2)
            loss = b_xent(logits, lbl)
            
            if loss < best:
                best = loss
                wait = 0
                best_weights = copy.deepcopy(self.model.state_dict())
            else:
                wait += 1
            if wait == self.pretrain_patience:
                break
            loss.backward()
            optimizer.step()
            
        if best_weights is not None:
            self.model.load_state_dict(best_weights)
            
        self.model.eval()
        with torch.no_grad():
            embeds = self.model.embed(features.unsqueeze(0), sp_adj)
        return embeds.squeeze(0)

    def train(self, debug=True):
        if self.logger: self.logger.info("STABLE: Rough Pre-processing (Jaccard Pruning)...")
        processed_adj = preprocess_adj(self.dataset.x, self.dataset.adj, threshold=self.threshold_jt, jaccard=True)
        
        embeds = self._pretrain(processed_adj)
        
        if self.logger: self.logger.info("STABLE: Refining Graph Structure...")
        adj_clean = preprocess_adj(embeds, self.dataset.adj, threshold=self.threshold_cos, jaccard=False)
        adj_clean_tensor = torch.FloatTensor(adj_clean.todense()).to(self.device)
        
        adj_final_tensor = get_reliable_neighbors(adj_clean_tensor, embeds, k=self.k, 
                                                  degree_threshold=self.degree_threshold, 
                                                  device=self.device)
        
        self.purified_data = deepcopy(self.dataset)
        adj_final_np = adj_final_tensor.cpu().numpy()
        self.purified_data.adj = sp.csr_matrix(adj_final_np)
        
        # 使用 utils 中的 EdgeStructure
        rows, cols = np.nonzero(adj_final_np)
        self.purified_data.edge = EdgeStructure(torch.tensor(rows), torch.tensor(cols))
        
        if self.logger: self.logger.info(f"STABLE: Structure Learning Finished.")

    def evaluation(self, task_type=None, backbone_type=None):
        # ... (保持不变)
        if self.purified_data is None:
            raise RuntimeError("Model has not been trained yet. Call .train() first.")
        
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
