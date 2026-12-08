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
# 0. 核心修复：动态稀疏矩阵归一化 (替代 PyG GCNConv 的内部逻辑)
# ==========================================
def normalize_sparse_adj(edge_index, edge_weight, num_nodes, device):
    """动态给边加上自环，并计算对称归一化邻接矩阵 D^{-0.5} A D^{-0.5}"""
    # 1. 加上自环 (Self-loops)
    loop_index = torch.arange(num_nodes, device=device).unsqueeze(0).repeat(2, 1)
    loop_weight = torch.ones(num_nodes, device=device)
    
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=device)
        
    edge_index = torch.cat([edge_index, loop_index], dim=1)
    edge_weight = torch.cat([edge_weight, loop_weight], dim=0)
    
    # 2. 构造稀疏张量并合并重复边 (Coalesce)
    adj = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes)).coalesce()
    indices = adj.indices()
    values = adj.values()
    
    # 3. 计算度矩阵 D (行求和)
    row_sum = torch.zeros(num_nodes, device=device)
    row_sum.scatter_add_(0, indices[0], values)
    
    # 4. 计算 D^{-0.5}
    d_inv_sqrt = row_sum.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0  # 防止孤立节点导致 Inf
    
    # 5. 归一化: A_norm_{i,j} = A_{i,j} * D^{-0.5}_i * D^{-0.5}_j
    norm_values = values * d_inv_sqrt[indices[0]] * d_inv_sqrt[indices[1]]
    
    return torch.sparse_coo_tensor(indices, norm_values, (num_nodes, num_nodes)).coalesce()


# ==========================================
# 1. RTGNN 核心损失函数与正则化模块
# ==========================================

def kl_loss_compute(pred, soft_targets, reduce=True, temperature=1):
    pred = pred / temperature
    soft_targets = soft_targets / temperature
    kl = F.kl_div(F.log_softmax(pred, dim=1), F.softmax(soft_targets, dim=1), reduction='none')
    if reduce:
        return torch.mean(torch.sum(kl, dim=1))
    else:
        return torch.sum(kl, 1)

class LabeledDividedLoss(nn.Module):
    def __init__(self, epochs, decay_w):
        super(LabeledDividedLoss, self).__init__()
        self.epochs = epochs
        self.increment = 0.5 / self.epochs
        self.decay_w = decay_w

    def forward(self, y_1, y_2, t, co_lambda=0.1, epoch=-1):
        loss_pick_1 = F.cross_entropy(y_1, t, reduction='none')
        loss_pick_2 = F.cross_entropy(y_2, t, reduction='none')
        loss_pick = loss_pick_1 + loss_pick_2

        ind_sorted = torch.argsort(loss_pick)
        loss_sorted = loss_pick[ind_sorted]
        
        forget_rate = self.increment * epoch
        remember_rate = 1 - forget_rate
        mean_v = loss_sorted.mean()
        
        idx_small = torch.where(loss_sorted < mean_v)[0]
        remember_rate_small = idx_small.shape[0] / t.shape[0]
        remember_rate = max(remember_rate, remember_rate_small)
        
        num_remember = int(remember_rate * len(loss_sorted))
        ind_update = ind_sorted[:num_remember]

        loss_clean = torch.sum(loss_pick[ind_update]) / y_1.shape[0]

        ind_all = torch.arange(t.shape[0], device=y_1.device)
        mask_unsel = torch.ones(t.shape[0], dtype=torch.bool, device=y_1.device)
        mask_unsel[ind_update] = False
        ind_update_1 = ind_all[mask_unsel]

        p_1 = F.softmax(y_1, dim=-1)
        p_2 = F.softmax(y_2, dim=-1)

        filter_condition = ((y_1.max(dim=1)[1][ind_update_1] != t[ind_update_1]) &
                            (y_1.max(dim=1)[1][ind_update_1] == y_2.max(dim=1)[1][ind_update_1]) &
                            (p_1.max(dim=1)[0][ind_update_1] * p_2.max(dim=1)[0][ind_update_1] > 
                             (1 - (1 - min(0.5, 1 / y_1.shape[0])) * epoch / self.epochs)))
        
        dc_idx = ind_update_1[filter_condition]

        if len(dc_idx) > 0:
            adaptive_weight = (p_1.max(dim=1)[0][dc_idx] * p_2.max(dim=1)[0][dc_idx]) ** (0.5 - 0.5 * epoch / self.epochs)
            pseudo_target = y_1.max(dim=1)[1][dc_idx]
            loss_dc = adaptive_weight * (F.cross_entropy(y_1[dc_idx], pseudo_target, reduction='none') + 
                                         F.cross_entropy(y_2[dc_idx], pseudo_target, reduction='none'))
            loss_dc = loss_dc.sum() / y_1.shape[0]
        else:
            loss_dc = torch.tensor(0.0, device=y_1.device)

        mask_remain = torch.ones(ind_update_1.shape[0], dtype=torch.bool, device=y_1.device)
        if len(dc_idx) > 0:
            for d_idx in dc_idx:
                mask_remain[ind_update_1 == d_idx] = False
        remain_idx = ind_update_1[mask_remain]

        loss1 = torch.sum(loss_pick[remain_idx]) / y_1.shape[0] if len(remain_idx) > 0 else torch.tensor(0.0, device=y_1.device)

        inter_view_loss = kl_loss_compute(y_1, y_2).mean() + kl_loss_compute(y_2, y_1).mean()

        return loss_clean + loss_dc + self.decay_w * loss1 + co_lambda * inter_view_loss

class PseudoLoss(nn.Module):
    def forward(self, y_1, y_2, idx_add, co_lambda=0.1):
        if len(idx_add) == 0:
            return torch.tensor(0.0, device=y_1.device)
        
        pseudo_label = y_1.max(dim=1)[1]
        loss_pick_1 = F.cross_entropy(y_1[idx_add], pseudo_label[idx_add], reduction='none')
        loss_pick_2 = F.cross_entropy(y_2[idx_add], pseudo_label[idx_add], reduction='none')
        loss_pick = loss_pick_1.mean() + loss_pick_2.mean()
        
        inter_view_loss = kl_loss_compute(y_1[idx_add], y_2[idx_add]).mean() + \
                          kl_loss_compute(y_2[idx_add], y_1[idx_add]).mean()
        return loss_pick + co_lambda * inter_view_loss

class IntraviewReg(nn.Module):
    def __init__(self, device):
        super(IntraviewReg, self).__init__()
        self.device = device

    def forward(self, y_1, y_2, idx_label, edge_index, edge_weight):
        if idx_label.shape[0] == 0:
            return torch.tensor(0.0, device=self.device)
            
        # 纯 PyTorch 实现的邻居一致性计算 (弃用原版缓慢的 scipy 转换)
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, (y_1.shape[0], y_1.shape[0])).coalesce()
        indices = adj.indices()
        values = adj.values()
        
        # 行归一化 D^-1 A
        row_sum = torch.zeros(y_1.shape[0], device=self.device)
        row_sum.scatter_add_(0, indices[0], values)
        r_inv = row_sum.pow(-1)
        r_inv[torch.isinf(r_inv)] = 0.0
        norm_values = values * r_inv[indices[0]]
        
        mask_src = torch.ones(y_1.shape[0], dtype=torch.bool, device=self.device)
        mask_dst = torch.zeros(y_1.shape[0], dtype=torch.bool, device=self.device)
        mask_dst[idx_label] = True
        
        edge_mask = mask_src[indices[0]] & mask_dst[indices[1]]
        filter_idx = torch.where(edge_mask)[0]
        
        if len(filter_idx) == 0:
            return torch.tensor(0.0, device=self.device)

        e_idx, e_wt = indices[:, filter_idx], norm_values[filter_idx]
        
        kl_1 = kl_loss_compute(y_1[e_idx[1]], y_1[e_idx[0]].detach(), reduce=False)
        kl_2 = kl_loss_compute(y_2[e_idx[1]], y_2[e_idx[0]].detach(), reduce=False)
        
        intra_view_loss = (e_wt * kl_1).sum() + (e_wt * kl_2).sum()
        return intra_view_loss / idx_label.shape[0]

class EstimateAdj(nn.Module):
    def __init__(self, in_channels, hidden_channels, n_neg, tau):
        super(EstimateAdj, self).__init__()
        self.estimator = GCN(in_feats=in_channels, hidden_feats=hidden_channels, num_classes=hidden_channels, dropout_rate=0.0)
        self.n_neg = n_neg
        self.tau = tau

    def forward(self, features, edge_index, num_nodes):
        # 【修复点】给预测器输入的图进行归一化
        norm_adj = normalize_sparse_adj(edge_index, None, num_nodes, features.device)
        representations = self.estimator(features, norm_adj)
        representations = F.normalize(representations, dim=-1)
        
        rec_loss = self.reconstruct_loss(edge_index, representations, num_nodes)
        return representations, rec_loss

    def get_estimated_weigths(self, edge_index, representations, origin_w=None):
        x0 = representations[edge_index[0]]
        x1 = representations[edge_index[1]]
        output = torch.sum(x0 * x1, dim=1)
        estimated_weights = F.relu(output)
        
        if estimated_weights.shape[0] != 0:
            estimated_weights[estimated_weights < self.tau] = 0.0
            if origin_w is not None:
                estimated_weights = origin_w + estimated_weights * (1 - origin_w)

        return estimated_weights, None

    def reconstruct_loss(self, edge_index, representations, num_nodes):
        # 负采样
        import torch_geometric.utils as utils
        randn = utils.negative_sampling(edge_index, num_nodes=num_nodes, num_neg_samples=self.n_neg * num_nodes)

        randn = randn[:, randn[0] < randn[1]]
        edge_index_sym = edge_index[:, edge_index[0] < edge_index[1]]
        
        neg0, neg1 = representations[randn[0]], representations[randn[1]]
        neg_score = torch.sum(neg0 * neg1, dim=1)

        pos0, pos1 = representations[edge_index_sym[0]], representations[edge_index_sym[1]]
        pos_score = torch.sum(pos0 * pos1, dim=1)
        
        rec_loss = (F.mse_loss(neg_score, torch.zeros_like(neg_score), reduction='sum') + 
                    F.mse_loss(pos_score, torch.ones_like(pos_score), reduction='sum')) * \
                   (num_nodes / (randn.shape[1] + edge_index_sym.shape[1] + 1e-8))
        return rec_loss

class Dual_GCN(nn.Module):
    def __init__(self, n_feat, n_hid, n_class, dropout):
        super(Dual_GCN, self).__init__()
        self.GCN_1 = GCN(in_feats=n_feat, hidden_feats=n_hid, num_classes=n_class, dropout_rate=dropout)
        self.GCN_2 = GCN(in_feats=n_feat, hidden_feats=n_hid, num_classes=n_class, dropout_rate=dropout)

    def forward(self, x, edge_index, edge_weight, num_nodes):
        # 【修复点】将带权重的边进行对称归一化并加自环
        norm_adj = normalize_sparse_adj(edge_index, edge_weight, num_nodes, x.device)
        x1 = self.GCN_1(x, norm_adj)
        x2 = self.GCN_2(x, norm_adj)
        return x1, x2

# ==========================================
# 2. OpenRTAG 标准 Baseline Wrapper
# ==========================================
class RTGNN(nn.Module):
    def __init__(self, config, dataset,logger):
        super(RTGNN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes
        self.num_features = dataset.num_features
        
        self.features = dataset.x.to(self.device)
        self.labels = dataset.y.to(self.device)
        self.train_idx = torch.tensor(dataset.train_idx, dtype=torch.long, device=self.device)
        self.val_idx = torch.tensor(dataset.val_idx, dtype=torch.long, device=self.device)
        self.test_idx = torch.tensor(dataset.test_idx, dtype=torch.long, device=self.device)
        
        if sp.issparse(dataset.adj):
            adj_coo = dataset.adj.tocoo()
            self.edge_index = torch.stack([torch.tensor(adj_coo.row), torch.tensor(adj_coo.col)], dim=0).to(self.device)
        else:
            self.edge_index = dataset.adj._indices().to(self.device)
            
        all_idx = torch.arange(self.num_nodes, device=self.device)
        mask = torch.ones(self.num_nodes, dtype=torch.bool, device=self.device)
        mask[self.train_idx] = False
        self.idx_unlabel = all_idx[mask]

        # 【优化】更精准的二分图 KNN，完美复现原版逻辑
        self.pred_edge_index = self._fast_knn_bipartite(self.features, config.rtgnn_k)

        self.predictor = Dual_GCN(n_feat=self.num_features, n_hid=config.hidden_dim, 
                                  n_class=self.num_classes, dropout=config.dropout).to(self.device)
        
        self.estimator = EstimateAdj(in_channels=self.num_features, hidden_channels=config.rtgnn_edge_hidden,
                                     n_neg=config.rtgnn_n_neg, tau=config.rtgnn_tau).to(self.device)

        self.criterion = LabeledDividedLoss(epochs=config.epochs, decay_w=config.rtgnn_decay_w)
        self.criterion_pse = PseudoLoss()
        self.intra_reg = IntraviewReg(device=self.device)

        self.optimizer = torch.optim.Adam(
            list(self.estimator.parameters()) + list(self.predictor.parameters()),
            lr=config.lr, weight_decay=config.weight_decay
        )
        
        self.best_pred_graph = None
        self.best_edge_idx = None
        self.best_model_wts = None
        self.final_pred = None

    def _fast_knn_bipartite(self, features, K):
        """精准复刻原版 KNN：只计算 Train->Unlabel 和 Unlabel->Train"""
        if K == 0:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)
            
        features_norm = F.normalize(features, p=2, dim=1)
        
        # 1. Train 找 Unlabel
        sim_t2u = torch.mm(features_norm[self.train_idx], features_norm[self.idx_unlabel].t())
        _, topk_u = sim_t2u.topk(K, dim=1)
        src_t = self.train_idx.unsqueeze(1).expand(-1, K).reshape(-1)
        dst_u = self.idx_unlabel[topk_u.view(-1)]
        
        # 2. Unlabel 找 Train
        sim_u2t = torch.mm(features_norm[self.idx_unlabel], features_norm[self.train_idx].t())
        _, topk_t = sim_u2t.topk(K, dim=1)
        src_u = self.idx_unlabel.unsqueeze(1).expand(-1, K).reshape(-1)
        dst_t = self.train_idx[topk_t.view(-1)]
        
        poten_edges = torch.stack([torch.cat([src_t, src_u]), torch.cat([dst_u, dst_t])], dim=0)
        return poten_edges

    def get_pseudo_label(self, pred0, pred1):
        max_idx_0, max_val_0 = pred0.max(dim=1)
        max_idx_1, max_val_1 = pred1.max(dim=1)
        
        filter_condition = (max_idx_0[self.idx_unlabel] == max_idx_1[self.idx_unlabel]) & \
                           (max_val_0[self.idx_unlabel] * max_val_1[self.idx_unlabel] > (self.config.rtgnn_th ** 2))
                           
        return self.idx_unlabel[filter_condition].detach()

    def train(self, debug=False):
        if self.logger:
            self.logger.info("Starting RTGNN Training...")
            
        best_val_acc = 0.0

        for epoch in range(self.config.epochs):
            self.predictor.train()
            self.estimator.train()
            self.optimizer.zero_grad()

            # 1. 图结构增强 (传递 edge_index 给 estimator，内部会归一化)
            representations, rec_loss = self.estimator(self.features, self.edge_index, self.num_nodes)
            
            pred_edge_index = torch.cat([self.edge_index, self.pred_edge_index], dim=1)
            origin_w = torch.cat([torch.ones(self.edge_index.shape[1], device=self.device), 
                                  torch.zeros(self.pred_edge_index.shape[1], device=self.device)])

            predictor_weights, _ = self.estimator.get_estimated_weigths(pred_edge_index, representations, origin_w)
            
            edge_remain_idx = torch.where(predictor_weights != 0)[0].detach()
            predictor_weights = predictor_weights[edge_remain_idx].detach()
            pred_edge_index = pred_edge_index[:, edge_remain_idx]

            # 2. 双路预测 (内部会归一化并加自环)
            log_pred_0, log_pred_1 = self.predictor(self.features, pred_edge_index, predictor_weights, self.num_nodes)
            pred = F.softmax(log_pred_0, dim=1).detach()
            pred1 = F.softmax(log_pred_1, dim=1).detach()

            # 3. 伪标签
            idx_add = self.get_pseudo_label(pred, pred1)

            # 4. 计算总损失
            if epoch == 0:
                loss_pred = F.cross_entropy(log_pred_0[self.train_idx], self.labels[self.train_idx]) + \
                            F.cross_entropy(log_pred_1[self.train_idx], self.labels[self.train_idx])
            else:
                loss_pred = self.criterion(log_pred_0[self.train_idx], log_pred_1[self.train_idx],
                                           self.labels[self.train_idx],
                                           co_lambda=self.config.rtgnn_co_lambda, epoch=epoch)

            if len(idx_add) != 0:
                loss_add = self.criterion_pse(log_pred_0, log_pred_1, idx_add, co_lambda=self.config.rtgnn_co_lambda)
            else:
                loss_add = torch.tensor(0.0, device=self.device)

            neighbor_kl_loss = self.intra_reg(log_pred_0, log_pred_1, self.train_idx, pred_edge_index, predictor_weights)
            
            total_loss = loss_pred + self.config.rtgnn_alpha * rec_loss + loss_add + \
                         self.config.rtgnn_co_lambda * neighbor_kl_loss

            total_loss.backward()
            self.optimizer.step()

            # --- 验证阶段 ---
            self.predictor.eval()
            with torch.no_grad():
                val_0, val_1 = self.predictor(self.features, pred_edge_index, predictor_weights, self.num_nodes)
                val_acc = (accuracy(val_0[self.val_idx], self.labels[self.val_idx]) + 
                           accuracy(val_1[self.val_idx], self.labels[self.val_idx])) / 2.0

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.best_pred_graph = predictor_weights.detach()
                self.best_edge_idx = pred_edge_index.detach()
                self.best_model_wts = copy.deepcopy(self.predictor.state_dict())

            if debug and epoch % 10 == 0 and self.logger:
                train_acc = (accuracy(log_pred_0[self.train_idx], self.labels[self.train_idx]) + 
                             accuracy(log_pred_1[self.train_idx], self.labels[self.train_idx])) / 2
                self.logger.info(f"Epoch {epoch:04d} | Loss: {total_loss.item():.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        self.predictor.load_state_dict(self.best_model_wts)
        self.predictor.eval()
        with torch.no_grad():
            out_0, out_1 = self.predictor(self.features, self.best_edge_idx, self.best_pred_graph, self.num_nodes)
            self.final_pred = (out_0 + out_1) / 2.0

        if self.logger:
            self.logger.info("RTGNN Training Finished.")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        if self.final_pred is None:
            raise RuntimeError("Please call train() before evaluation().")
        
        test_acc = accuracy(self.final_pred[self.test_idx], self.labels[self.test_idx])
        if self.logger:
            self.logger.info(f"RTGNN Test Accuracy: {test_acc:.2f}%")
        return test_acc