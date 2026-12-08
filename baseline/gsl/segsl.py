import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
from copy import deepcopy
# import dgl  <-- 移除 DGL 引用

# 引入 Benchmark 通用组件
from backbone.gcn import GCN
from utils.utils import EdgeStructure
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

# 引入 SE-GSL 特有的熵计算模块
from utils.entropy.partitionTree import PartitionTree
from utils.entropy.sample import get_community
from utils.entropy.max1SE import get_weight, knn_maxE1, get_adj_matrix, add_knn
from utils.entropy.reshape import reshape

class SEGSL(nn.Module):
    def __init__(self, config, dataset, logger):
        super(SEGSL, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.feat_dim = dataset.num_features
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # Params
        self.iterations = config.segsl_iterations
        self.K = config.segsl_K
        self.theta = config.segsl_theta
        
        self.lr = config.lr
        self.weight_decay = config.weight_decay
        self.epochs = getattr(config, "method_epochs", config.epochs)
        self.dropout = config.dropout
        
        self.purified_data = None

    def _add_self_loops_torch(self, src, dst, num_nodes):
        """
        替代 dgl.add_self_loop 的原生 PyTorch 实现
        """
        # 1. 过滤掉已有的自环 (防止重复)
        mask = src != dst
        src = src[mask]
        dst = dst[mask]
        
        # 2. 添加所有节点的自环
        loop_index = torch.arange(0, num_nodes, dtype=torch.long, device=src.device)
        
        src = torch.cat([src, loop_index])
        dst = torch.cat([dst, loop_index])
        
        return src, dst

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting SE-GSL Structure Learning...")

        features = self.dataset.x.to(self.device)
        labels = self.dataset.y.to(self.device)
        
        if sp.issparse(self.dataset.adj):
            adj_current = self.dataset.adj
        else:
            adj_current = sp.csr_matrix(self.dataset.adj.numpy())
            
        adj_coo = adj_current.tocoo()
        # edge_index Shape: [2, E]
        edge_index = torch.stack([
            torch.from_numpy(adj_coo.row), 
            torch.from_numpy(adj_coo.col)
        ]).long().to(self.device)

        best_val_acc = 0.0
        best_adj = adj_current
        
        for it in range(self.iterations):
            if self.logger: self.logger.info(f"--- Iteration {it+1}/{self.iterations} ---")
            
            # A. Train GNN
            model = GCN(
                in_feats=self.feat_dim, 
                hidden_feats=self.config.hidden_dim, 
                num_classes=self.num_classes, 
                dropout_rate=self.dropout
            ).to(self.device)
            
            optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            model.preprocess(adj_current, features)
            
            best_epoch_val = 0.0
            model.train()
            for epoch in range(self.epochs):
                optimizer.zero_grad()
                logits = model.model_forward(None, self.device)
                loss = F.cross_entropy(logits[self.dataset.train_idx], labels[self.dataset.train_idx])
                loss.backward()
                optimizer.step()
                
                with torch.no_grad():
                    model.eval()
                    val_logits = model.model_forward(None, self.device)
                    val_acc = (val_logits[self.dataset.val_idx].argmax(1) == labels[self.dataset.val_idx]).float().mean().item()
                    model.train()
                
                if val_acc > best_epoch_val:
                    best_epoch_val = val_acc
            
            if self.logger: self.logger.info(f"GNN Best Val Acc: {best_epoch_val:.4f}")
            
            if best_epoch_val > best_val_acc:
                best_val_acc = best_epoch_val
                best_adj = adj_current
            
            # B. Structure Refinement
            with torch.no_grad():
                model.eval()
                logits = model.model_forward(None, self.device)
                
                k = knn_maxE1(edge_index, logits, self.device)
                edge_index_2 = add_knn(k, logits, edge_index, self.device)
                
                weight = get_weight(logits, edge_index_2)
                adj_matrix_dense = get_adj_matrix(self.num_nodes, edge_index_2, weight)
                
                # CPU Processing
                code_tree = PartitionTree(adj_matrix=adj_matrix_dense.detach().cpu().numpy())
                code_tree.build_coding_tree(self.K)
                
                community, isleaf = get_community(code_tree)
                
                # Reshape returns [2, M] tensor
                new_edge_index_1 = reshape(community, code_tree, isleaf, self.theta)
                new_edge_index_2 = reshape(community, code_tree, isleaf, self.theta)
                
                # Transpose to [M, 2] for concatenation
                sampled_edges = torch.cat((new_edge_index_1.t(), new_edge_index_2.t()), dim=0)
                sampled_edges = torch.unique(sampled_edges, dim=0) # [N_sampled, 2]
                
                # [Fix]: Transpose edge_index to [E, 2] before cat
                candidates = torch.cat((sampled_edges, edge_index.t().cpu()), dim=0)
                candidates = torch.unique(candidates, dim=0) # [N_cand, 2]
                
                add_num = sampled_edges.shape[0]
                # Transpose back to [2, N_cand] for weight calculation
                candidates_t = candidates.t().to(self.device)
                
                cand_weights = get_weight(logits, candidates_t)
                
                if candidates.shape[0] > add_num:
                     _, delete_idx = torch.topk(cand_weights, k=add_num, largest=False)
                     delete_mask = torch.ones(candidates.shape[0], dtype=torch.bool, device=self.device)
                     delete_mask[delete_idx] = False
                     final_edges = candidates[delete_mask.cpu()]
                else:
                    final_edges = candidates

                # Reconstruct Graph
                src = final_edges[:, 0].to(self.device)
                dst = final_edges[:, 1].to(self.device)
                
                src, dst = self._add_self_loops_torch(src, dst, self.num_nodes)
                
                # Stack back to [2, E_new]
                edge_index = torch.stack([src, dst], dim=0)
                
                data_ones = np.ones(len(src))
                adj_current = sp.csr_matrix(
                    (data_ones, (src.cpu().numpy(), dst.cpu().numpy())), 
                    shape=(self.num_nodes, self.num_nodes)
                )

        self.purified_data = deepcopy(self.dataset)
        self.purified_data.adj = best_adj
        adj_coo = best_adj.tocoo()
        self.purified_data.edge = EdgeStructure(
            torch.from_numpy(adj_coo.row), 
            torch.from_numpy(adj_coo.col)
        )
        
        if self.logger: self.logger.info("SE-GSL Training Finished.")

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
