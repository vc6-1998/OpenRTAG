import copy
from typing import List, Tuple

import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, GCNConv, Sequential
from torch_geometric.utils.dropout import dropout_adj

from task.utils import accuracy


class _GraFNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_layers: List[int]):
        super().__init__()
        layers = []
        for in_ch, out_ch in zip([in_dim] + hidden_layers[:-1], hidden_layers):
            layers.append((GCNConv(in_ch, out_ch), "x, edge_index -> x"))
            layers.append(BatchNorm(out_ch, momentum=0.99))
            layers.append(nn.PReLU())
        self.model = Sequential("x, edge_index", layers)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.model(x, edge_index)


class GraFN(nn.Module):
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
        self.train_mask = self._indices_to_mask(self.train_idx, self.num_nodes).to(self.device)

        self.edge_index = self._build_edge_index(dataset.adj).to(self.device)

        hidden_dim = int(getattr(config, "grafn_hidden_dim", 128))
        rep_dim = int(getattr(config, "grafn_rep_dim", hidden_dim))
        hidden_layers = [hidden_dim, rep_dim]

        self.encoder = _GraFNEncoder(self.x.shape[1], hidden_layers).to(self.device)
        self.classifier = nn.Linear(rep_dim, self.num_classes).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.classifier.parameters()),
            lr=float(getattr(config, "grafn_lr", config.lr)),
            weight_decay=float(getattr(config, "grafn_weight_decay", config.weight_decay)),
        )

        self.tau = float(getattr(config, "grafn_tau", 0.1))
        self.thres = float(getattr(config, "grafn_threshold", 0.9))
        self.lam = float(getattr(config, "grafn_lam", 0.5))
        self.lam2 = float(getattr(config, "grafn_lam2", 0.5))
        self.df_1 = float(getattr(config, "grafn_df_1", 0.5))
        self.de_1 = float(getattr(config, "grafn_de_1", 0.5))
        self.df_2 = float(getattr(config, "grafn_df_2", 0.2))
        self.de_2 = float(getattr(config, "grafn_de_2", 0.2))

        self.epochs = int(getattr(config, "method_epochs", config.epochs))
        self.patience = int(getattr(config, "grafn_patience", 200))
        self.debug = bool(getattr(config, "debug", False))

        self.final_pred = None

    @staticmethod
    def _indices_to_mask(indices: torch.Tensor, n: int) -> torch.Tensor:
        mask = torch.zeros(n, dtype=torch.bool, device=indices.device)
        mask[indices] = True
        return mask

    @staticmethod
    def _build_edge_index(adj_matrix) -> torch.Tensor:
        if sp.issparse(adj_matrix):
            coo = adj_matrix.tocoo()
            row = torch.tensor(coo.row, dtype=torch.long)
            col = torch.tensor(coo.col, dtype=torch.long)
            edge_index = torch.stack([row, col], dim=0)
        else:
            edge_index = adj_matrix._indices().long()

        undirected = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        undirected = torch.unique(undirected.t(), dim=0).t()
        return undirected

    def _drop_features(self, x: torch.Tensor, p: float) -> torch.Tensor:
        if p <= 0.0:
            return x
        x_aug = x.clone()
        drop_mask = torch.rand(x_aug.shape[1], device=x_aug.device) < p
        x_aug[:, drop_mask] = 0.0
        return x_aug

    def _augment(self, x: torch.Tensor, edge_index: torch.Tensor, de: float, df: float) -> Tuple[torch.Tensor, torch.Tensor]:
        if de > 0.0:
            edge_index_aug, _ = dropout_adj(edge_index, p=de, force_undirected=True)
        else:
            edge_index_aug = edge_index
        x_aug = self._drop_features(x, df)
        return x_aug, edge_index_aug

    def _sample_supports(self) -> Tuple[torch.Tensor, torch.Tensor]:
        train_labels = self.y[self.train_idx]
        valid_mask = train_labels >= 0
        train_idx_valid = self.train_idx[valid_mask]
        train_labels_valid = train_labels[valid_mask]

        classes = torch.unique(train_labels_valid).tolist()
        classes = [int(c) for c in classes if c >= 0]
        if not classes:
            raise RuntimeError("GraFN: no labeled training nodes available.")

        class_to_nodes = {}
        for cls in classes:
            class_nodes = train_idx_valid[train_labels_valid == cls]
            class_to_nodes[cls] = class_nodes

        batch_size = min(nodes.numel() for nodes in class_to_nodes.values())
        if batch_size <= 0:
            raise RuntimeError("GraFN: support batch size is zero.")

        support_indices = []
        label_rows = []
        for cls in classes:
            nodes = class_to_nodes[cls]
            if nodes.numel() >= batch_size:
                perm = torch.randperm(nodes.numel(), device=self.device)[:batch_size]
                picked = nodes[perm]
            else:
                rand_ids = torch.randint(0, nodes.numel(), (batch_size,), device=self.device)
                picked = nodes[rand_ids]
            support_indices.append(picked)

            one_hot = torch.zeros((batch_size, self.num_classes), device=self.device)
            one_hot[:, cls] = 1.0
            label_rows.append(one_hot)

        support_idx = torch.cat(support_indices, dim=0)
        label_matrix = torch.cat(label_rows, dim=0)
        return support_idx, label_matrix

    def _snn(self, query: torch.Tensor, supports: torch.Tensor, support_labels: torch.Tensor) -> torch.Tensor:
        query = F.normalize(query, dim=1)
        supports = F.normalize(supports, dim=1)
        probs = F.softmax((query @ supports.t()) / self.tau, dim=1)
        return probs @ support_labels

    def _label_guided_loss(
        self,
        anchor_rep: torch.Tensor,
        pos_rep: torch.Tensor,
        support_idx: torch.Tensor,
        label_matrix: torch.Tensor,
    ) -> torch.Tensor:
        anchor_support = anchor_rep[support_idx]
        pos_support = pos_rep[support_idx]

        probs = self._snn(anchor_rep, anchor_support, label_matrix)
        with torch.no_grad():
            targets = self._snn(pos_rep, pos_support, label_matrix)
            confidence = targets.max(dim=1).values > self.thres
            keep = confidence | self.train_mask

            gt_onehot = F.one_hot(self.y[self.train_idx], num_classes=self.num_classes).float()
            targets[self.train_idx] = gt_onehot

            probs = probs[keep]
            targets = targets[keep]

        return -(targets * torch.log(probs.clamp_min(1e-12))).sum(dim=1).mean()

    def _forward_classifier(self, rep: torch.Tensor) -> torch.Tensor:
        return self.classifier(rep)

    def train(self, debug=False):
        if self.logger:
            self.logger.info("GraFN: training started.")

        best_val = -1.0
        best_state = None
        wait = 0

        for epoch in range(self.epochs):
            self.encoder.train()
            self.classifier.train()
            self.optimizer.zero_grad()

            x1, e1 = self._augment(self.x, self.edge_index, self.de_1, self.df_1)
            x2, e2 = self._augment(self.x, self.edge_index, self.de_2, self.df_2)

            rep1 = self.encoder(x1, e1)
            rep2 = self.encoder(x2, e2)

            support_idx, label_matrix = self._sample_supports()
            consistency_loss = self._label_guided_loss(rep1, rep2, support_idx, label_matrix)
            unsup_loss = 2.0 - 2.0 * F.cosine_similarity(rep1, rep2, dim=1).mean()

            logits1 = self._forward_classifier(rep1)
            logits2 = self._forward_classifier(rep2)
            sup_loss = 0.5 * (
                F.cross_entropy(logits1[self.train_idx], self.y[self.train_idx])
                + F.cross_entropy(logits2[self.train_idx], self.y[self.train_idx])
            )

            loss = sup_loss + self.lam * consistency_loss + self.lam2 * unsup_loss
            loss.backward()
            self.optimizer.step()

            self.encoder.eval()
            self.classifier.eval()
            with torch.no_grad():
                rep_eval = self.encoder(self.x, self.edge_index)
                logits_eval = self._forward_classifier(rep_eval)
                train_acc = accuracy(logits_eval[self.train_idx], self.y[self.train_idx])
                val_acc = accuracy(logits_eval[self.val_idx], self.y[self.val_idx])
                test_acc = accuracy(logits_eval[self.test_idx], self.y[self.test_idx])

            if val_acc > best_val:
                best_val = val_acc
                wait = 0
                best_state = {
                    "encoder": copy.deepcopy(self.encoder.state_dict()),
                    "classifier": copy.deepcopy(self.classifier.state_dict()),
                }
            else:
                wait += 1

            if (debug or self.debug) and self.logger:
                self.logger.info(
                    f"[GraFN][{epoch+1:04d}] total={loss.item():.4f} "
                    f"sup={sup_loss.item():.4f} llc={consistency_loss.item():.4f} lnc={unsup_loss.item():.4f} "
                    f"train={train_acc:.2f} val={val_acc:.2f} test={test_acc:.2f}"
                )

            if wait >= self.patience:
                if self.logger:
                    self.logger.info(f"GraFN: early stopping at epoch {epoch+1}.")
                break

        if best_state is not None:
            self.encoder.load_state_dict(best_state["encoder"])
            self.classifier.load_state_dict(best_state["classifier"])

        self.encoder.eval()
        self.classifier.eval()
        with torch.no_grad():
            rep = self.encoder(self.x, self.edge_index)
            self.final_pred = self._forward_classifier(rep)

        if self.logger:
            self.logger.info("GraFN: training finished.")

    def evaluation(self, task_type="node_classification", backbone_type="gcn"):
        if self.final_pred is None:
            raise RuntimeError("Run .train() first.")
        test_acc = accuracy(self.final_pred[self.test_idx], self.y[self.test_idx])
        if self.logger:
            self.logger.info(f"GraFN Test Accuracy: {test_acc:.2f}%")
        return test_acc
