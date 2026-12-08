from copy import deepcopy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task
from utils.artifacts import ensure_artifact, resolve_artifact_path
from utils.utils import EdgeStructure


class GraphEdit(nn.Module):
    def __init__(self, config, dataset, logger):
        super(GraphEdit, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        self.data_name = config.data_name

        self.feat_dim = self.dataset.x.shape[1]
        self.num_classes = dataset.num_classes

        self.adj = self._apply_structure_edits()

        self.purified_data = None

    def _get_preprocess_option(self, key, default=None):
        preprocess = getattr(self.config, "preprocess", None)
        if preprocess is not None and hasattr(preprocess, key):
            value = getattr(preprocess, key)
            if value is not None:
                return value
        return getattr(self.config, key, default)
    def _apply_structure_edits(self):
        action_path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.data_name,
            filename="graphedit_structure_actions.npy",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )

        if sp.issparse(self.dataset.adj):
            adj = torch.FloatTensor(self.dataset.adj.todense())
        else:
            adj = torch.FloatTensor(self.dataset.adj)

        ensure_artifact(
            action_path,
            config=self.config,
            logger=self.logger,
            artifact_name="GraphEdit structure action cache",
            prepare_hint=(
                "Please run `python textprocess/methods/graphedit_prep.py --data <data_name> --data_type <scenario> "
                "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode prepare` first."
            ),
            generator=lambda: __import__(
                "textprocess.methods.graphedit_prep",
                fromlist=["run_llm_verification"],
            ).run_llm_verification(
                self.data_name,
                self.config.data_type,
                self.config.data_root,
                node_ratio=self.config.node_ratio,
                edge_ratio=self.config.edge_ratio,
                modify_ratio=self.config.modify_ratio,
                llm_model_path=self._get_preprocess_option("llm_model_path"),
                batch_size=self._get_preprocess_option("llm_batch_size", 16),
            ),
        )

        if self.logger:
            self.logger.info(f"GraphEdit: Loading structure actions from {action_path}...")
        actions = np.load(action_path)

        count_add = 0
        count_del = 0
        for u, v, act in actions:
            u, v = int(u), int(v)
            if act == 1:
                adj[u, v] = 1.0
                adj[v, u] = 1.0
                count_add += 1
            elif act == -1:
                adj[u, v] = 0.0
                adj[v, u] = 0.0
                count_del += 1

        if self.logger:
            self.logger.info(f"GraphEdit: Added {count_add} edges, Deleted {count_del} edges.")

        adj.fill_diagonal_(1.0)
        return adj.to(self.device)

    def train(self, debug=False):
        self.purified_data = deepcopy(self.dataset)
        self.purified_data.adj = sp.csr_matrix(self.adj.cpu().numpy())
        rows, cols = torch.nonzero(self.adj, as_tuple=True)
        self.purified_data.edge = EdgeStructure(rows.cpu(), cols.cpu())

        if self.logger:
            self.logger.info(
                "GraphEdit: Structure editing finished. Downstream training will be handled by task evaluation."
            )

    def evaluation(self, task_type=None, backbone_type=None):
        if self.purified_data is None:
            raise RuntimeError("Run .train() first.")

        task_type = task_type or self.config.task
        backbone_type = backbone_type or self.config.backbone

        if task_type == "node_classification":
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
                debug=self.config.debug,
            )
        if task_type == "node_clustering":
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
                debug=self.config.debug,
            )
        if task_type == "link_prediction":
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
                debug=self.config.debug,
            )
        raise NotImplementedError(f"Task type {task_type} is not supported.")
