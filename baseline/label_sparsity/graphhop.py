import copy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from task.utils import accuracy


def _random_walk_normalize(adj: sp.spmatrix) -> sp.csr_matrix:
    row_sum = np.array(adj.sum(1)).astype(float).flatten()
    r_inv = np.power(row_sum, -1.0)
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    return r_mat_inv.dot(adj).tocsr()


def _pure_k_hops(adj: sp.spmatrix, k: int) -> sp.csr_matrix:
    if k <= 1:
        return adj.tocsr()
    multi_adj = adj.tocsr()
    pre_multi_adj = [adj.tocsr()]
    for _ in range(k - 1):
        multi_adj = multi_adj.dot(adj)
        multi_adj = multi_adj - sp.diags(multi_adj.diagonal())
        multi_adj = multi_adj.tolil()
        for prev in pre_multi_adj:
            multi_adj[prev.nonzero()] = 0
        multi_adj = multi_adj.tocsr()
        pre_multi_adj.append(multi_adj)
    return multi_adj


def _sparse_mx_to_torch_sparse_tensor(sparse_mx: sp.spmatrix) -> torch.Tensor:
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()


class _LogisticRegression(nn.Module):
    def __init__(self, num_feat: int, num_classes: int, temperature: float):
        super().__init__()
        self.linear = nn.Linear(num_feat, num_classes)
        self.temperature = temperature

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.linear(feat), dim=1)

    def predict_soft_labels(self, feat: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.linear(feat), dim=1)

    def predict_temp_soft_labels(self, feat: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.linear(feat) / self.temperature, dim=1)


class GraphHop(nn.Module):
    def __init__(self, config, dataset, logger):
        super().__init__()
        self.config = config
        self.dataset = dataset
        self.logger = logger
        self.device = config.device

        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes

        self.x = dataset.x.float().to(self.device)
        self.y = dataset.y.long().to(self.device)

        self.train_idx = torch.tensor(dataset.train_idx, dtype=torch.long, device=self.device)
        self.val_idx = torch.tensor(dataset.val_idx, dtype=torch.long, device=self.device)
        self.test_idx = torch.tensor(dataset.test_idx, dtype=torch.long, device=self.device)

        self.train_mask = self._indices_to_mask(self.train_idx, self.num_nodes)
        self.val_mask = self._indices_to_mask(self.val_idx, self.num_nodes)

        self.one_hot_labels = self._build_one_hot_labels(self.y, self.num_classes).to(self.device)

        adj = self._build_sparse_adj(dataset.adj)
        one_hops_adj = _random_walk_normalize(_pure_k_hops(adj, 1))
        two_hops_adj = _random_walk_normalize(_pure_k_hops(adj, 2))

        self.one_hops_adj = _sparse_mx_to_torch_sparse_tensor(one_hops_adj).to(self.device)
        self.two_hops_adj = _sparse_mx_to_torch_sparse_tensor(two_hops_adj).to(self.device)

        self.iterations = int(getattr(config, "graphhop_iterations", 100))
        self.inner_epochs = int(getattr(config, "graphhop_inner_epochs", 1000))
        self.early_stopping = int(getattr(config, "graphhop_early_stopping", 10))

        self.temperature = float(getattr(config, "graphhop_temperature", 0.1))
        self.alpha = float(getattr(config, "graphhop_alpha", 1.0))
        self.beta = float(getattr(config, "graphhop_beta", 1.0))
        self.w1 = float(getattr(config, "graphhop_w1", 0.5))
        self.w2 = float(getattr(config, "graphhop_w2", 0.5))
        self.batch_prop = int(getattr(config, "graphhop_batch_prop", 512))

        self.lr = float(getattr(config, "graphhop_lr", 0.01))
        self.weight_decay = float(getattr(config, "graphhop_weight_decay", 5e-4))
        self.debug = bool(getattr(config, "debug", False))

        self.final_pred = None

    @staticmethod
    def _indices_to_mask(indices: torch.Tensor, n: int) -> torch.Tensor:
        mask = torch.zeros(n, dtype=torch.bool, device=indices.device)
        mask[indices] = True
        return mask

    @staticmethod
    def _build_sparse_adj(adj_matrix) -> sp.csr_matrix:
        if sp.issparse(adj_matrix):
            adj = adj_matrix.tocsr()
        else:
            idx = adj_matrix._indices().cpu().numpy()
            vals = np.ones(idx.shape[1], dtype=np.float32)
            n = int(adj_matrix.shape[0])
            adj = sp.csr_matrix((vals, (idx[0], idx[1])), shape=(n, n))
        adj = adj + adj.transpose()
        adj.data = np.ones_like(adj.data)
        return adj.tocsr()

    @staticmethod
    def _build_one_hot_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
        one_hot = torch.zeros((labels.shape[0], num_classes), dtype=torch.float32)
        valid = labels >= 0
        if valid.any():
            one_hot[valid] = F.one_hot(labels[valid], num_classes=num_classes).float().cpu()
        return one_hot

    def _fit_lr(
        self,
        step: int,
        feat: torch.Tensor,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        y_val: torch.Tensor,
        prev_model,
    ):
        num_feat = feat.shape[1]
        num_classes = labels.shape[1]

        pseudo_mask = ~train_mask

        x_train = feat[train_mask]
        y_train = labels[train_mask]
        x_pseudo = feat[pseudo_mask]
        y_pseudo = labels[pseudo_mask]
        x_val = feat[val_mask]

        if step <= 1 or prev_model is None:
            model = _LogisticRegression(num_feat, num_classes, self.temperature).to(self.device)
        else:
            model = prev_model

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        new_batch_prop = float(self.batch_prop / feat.shape[0])
        new_batch_prop = max(min(new_batch_prop, 1.0), 1.0 / feat.shape[0])

        best_model = copy.deepcopy(model)
        best_val_loss = float("inf")
        wait = 0

        for _ in range(self.inner_epochs):
            model.train()
            n_splits = max(1, int(1.0 / new_batch_prop) + 1)
            for j in range(n_splits):
                l0 = int(y_train.shape[0] * j * new_batch_prop)
                l1 = int(y_train.shape[0] * (j + 1) * new_batch_prop)
                y_train_batch = y_train[l0:l1]
                x_train_batch = x_train[l0:l1]
                if y_train_batch.shape[0] == 0:
                    continue

                p0 = int(y_pseudo.shape[0] * j * new_batch_prop)
                p1 = int(y_pseudo.shape[0] * (j + 1) * new_batch_prop)
                y_pseudo_batch = y_pseudo[p0:p1]
                x_pseudo_batch = x_pseudo[p0:p1]

                optimizer.zero_grad()
                y_train_log_prob = model(x_train_batch)

                if step == 0 or y_pseudo_batch.shape[0] == 0:
                    entropy_train = (y_train_batch * y_train_log_prob).sum()
                else:
                    y_pseudo_log_prob = model(x_pseudo_batch)
                    num_train = y_train_batch.shape[0]
                    num_pseudo = y_pseudo_batch.shape[0]
                    entropy_train = (
                        (y_train_batch * y_train_log_prob).sum() / num_train
                        + self.alpha * (y_pseudo_batch * y_pseudo_log_prob).sum() / (num_pseudo * num_classes)
                        + self.beta * (torch.exp(y_pseudo_log_prob) * y_pseudo_log_prob).sum() / (num_pseudo * num_classes)
                    )

                loss_train = -entropy_train
                loss_train.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                y_log_prob_val = model(x_val)
                val_loss = -(y_val * y_log_prob_val).sum().item()

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_model = copy.deepcopy(model)
                wait = 0
            else:
                wait += 1

            if wait >= self.early_stopping:
                break

        return best_model

    def train(self, debug=False):
        if self.logger:
            self.logger.info("GraphHop: training started.")

        new_feat = self.x

        pseudo_labels = torch.zeros_like(self.one_hot_labels)
        pseudo_labels[self.train_mask] = self.one_hot_labels[self.train_mask]

        y_val = self.one_hot_labels[self.val_mask]

        prev_model = [None, None]
        best_val = -1.0
        best_pred = None

        for i in range(self.iterations + 1):
            one_agg_feat = torch.spmm(self.one_hops_adj, new_feat)
            two_agg_feat = torch.spmm(self.two_hops_adj, new_feat)

            one_new_feat = torch.cat((new_feat, one_agg_feat), dim=1)
            two_new_feat = torch.cat((new_feat, one_agg_feat, two_agg_feat), dim=1)

            clf_1 = self._fit_lr(i, one_new_feat, pseudo_labels, self.train_mask, self.val_mask, y_val, prev_model[0])
            clf_2 = self._fit_lr(i, two_new_feat, pseudo_labels, self.train_mask, self.val_mask, y_val, prev_model[1])

            prev_model[0] = clf_1
            prev_model[1] = clf_2

            pseudo_labels = (
                self.w1 * clf_1.predict_temp_soft_labels(one_new_feat).detach()
                + (1.0 - self.w1) * clf_2.predict_temp_soft_labels(two_new_feat).detach()
            )
            pseudo_labels[self.train_mask] = self.one_hot_labels[self.train_mask]

            new_feat = (
                self.w2 * clf_1.predict_soft_labels(one_new_feat).detach()
                + (1.0 - self.w2) * clf_2.predict_soft_labels(two_new_feat).detach()
            )

            train_acc = accuracy(new_feat[self.train_idx], self.y[self.train_idx])
            val_acc = accuracy(new_feat[self.val_idx], self.y[self.val_idx])
            test_acc = accuracy(new_feat[self.test_idx], self.y[self.test_idx])

            if val_acc > best_val:
                best_val = val_acc
                best_pred = new_feat.clone()

            if (debug or self.debug) and self.logger:
                self.logger.info(
                    f"[GraphHop][Iter {i:03d}] train={train_acc:.2f} val={val_acc:.2f} test={test_acc:.2f}"
                )

        self.final_pred = best_pred if best_pred is not None else new_feat

        if self.logger:
            self.logger.info("GraphHop: training finished.")

    def evaluation(self, task_type="node_classification", backbone_type="gcn"):
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
        test_acc = accuracy(self.final_pred[self.test_idx], self.y[self.test_idx])
        if self.logger:
            self.logger.info(f"GraphHop Test Accuracy: {test_acc:.2f}%")
        return test_acc
