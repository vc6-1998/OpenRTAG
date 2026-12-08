import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class _TAPEBranch(nn.Module):
    """
    Per-feature graph learner used by the TAPE adaptation.
    Each branch receives one frozen semantic feature view and learns a
    lightweight graph-aware classifier on top of it.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_heads, dropout):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gat1 = GATConv(hidden_dim, hidden_dim, num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, 1, dropout=dropout)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, features, edge_index):
        hidden = self.input_proj(features)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        hidden = self.gat1(hidden, edge_index)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        hidden = self.gat2(hidden, edge_index)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.output_proj(hidden)


class TAPE(nn.Module):
    """
    A backbone-oriented TAPE adaptation.

    Compared with the full paper, this module only keeps the downstream
    graph-learning part: multiple frozen semantic views are consumed by
    independent graph branches and then ensembled at the logits level.

    Expected feature views:
    - orig: original semantic feature
    - expl: explanation-enhanced semantic feature
    - pred: prediction-oriented semantic feature

    When some views are unavailable, callers may reuse existing features as
    fallbacks, which keeps the module compatible with the current project.
    """

    def __init__(
        self,
        orig_feat_dim,
        expl_feat_dim,
        pred_feat_dim,
        hidden_dim,
        output_dim,
        num_heads,
        dropout,
    ):
        super().__init__()
        self.orig_branch = _TAPEBranch(
            input_dim=orig_feat_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.expl_branch = _TAPEBranch(
            input_dim=expl_feat_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.pred_branch = _TAPEBranch(
            input_dim=pred_feat_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Start from uniform averaging while still allowing slight adaptation.
        self.branch_logits = nn.Parameter(torch.zeros(3, dtype=torch.float))

    def _resolve_views(self, x, tape_features):
        if isinstance(tape_features, dict):
            orig_x = tape_features.get("orig", x)
            expl_x = tape_features.get("expl", orig_x)
            pred_x = tape_features.get("pred", expl_x)
            return orig_x, expl_x, pred_x

        orig_x = x
        expl_x = tape_features if tape_features is not None else x
        pred_x = expl_x
        return orig_x, expl_x, pred_x

    def forward(self, x, tape_features, edge_index):
        orig_x, expl_x, pred_x = self._resolve_views(x, tape_features)

        logits_orig = self.orig_branch(orig_x, edge_index)
        logits_expl = self.expl_branch(expl_x, edge_index)
        logits_pred = self.pred_branch(pred_x, edge_index)

        weights = torch.softmax(self.branch_logits, dim=0)
        return (
            weights[0] * logits_orig
            + weights[1] * logits_expl
            + weights[2] * logits_pred
        )
