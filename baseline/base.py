import torch
import torch.nn as nn


class BaseModel(nn.Module):
    def __init__(self, config, dataset, logger):
        super(BaseModel, self).__init__()
        self.config = config
        self.dataset = dataset
        self.logger = logger
        self.device = config.device
        self.dataset = dataset

    def train(self, debug=False):
        """
        BaseModel 没有预训练阶段，它只在 evaluation 中进行标准的 GNN 训练。
        """
        self.logger.info("BaseModel: No pretraining phase.")
        pass

    def evaluation(self, task_type=None, backbone_type=None):
        task_type = task_type or self.config.task
        backbone_type = (backbone_type or self.config.backbone).lower()
        self.logger.info(f"BaseModel: Evaluating with {backbone_type} on {task_type}...")

        if task_type == 'node_classification':
            from task.node_classification import node_classification_task

            return node_classification_task(
                data=self.dataset,
                imbtype=self.config.data_type,
                logger=self.logger,
                device=self.device,
                gnn_type=backbone_type,

                hidden_dim=self.config.hidden_dim,
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
                epochs=self.config.epochs,
                dropout=self.config.dropout,

                # imbtype=self.config.data_type,
                debug=self.config.debug
            )
        elif task_type == 'node_clustering':
            from task.node_clustering import node_clustering_task

            return node_clustering_task(
                data=self.dataset,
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
            from task.link_prediction import link_prediction_task

            return link_prediction_task(
                data=self.dataset,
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
