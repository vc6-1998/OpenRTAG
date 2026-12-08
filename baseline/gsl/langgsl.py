import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
import scipy.sparse as sp

from backbone.gcn import GCN
from backbone.mlp import MLP
from utils.artifacts import ensure_artifact, resolve_artifact_path
from utils.utils import EdgeStructure, normalize_dense, symmetry, knn_graph
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

class LangGSL(nn.Module):
    def __init__(self, config, dataset, logger):
        super(LangGSL, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        self.clean = bool(getattr(config, "langgsl_clean", False))
        
        if self.clean:
            self._try_load_cleaned_features()

        # 此时 dataset.x 已经是高质量 SBERT 特征了
        self.feat_dim = dataset.num_features 
        self.num_classes = dataset.num_classes
        self.num_nodes = dataset.num_node
        
        # Hyperparameters
        self.lr_lm = config.langgsl_lr_lm
        self.lr_gslm = config.langgsl_lr_gslm
        self.alpha = config.langgsl_alpha
        self.beta = config.langgsl_beta
        self.k = config.langgsl_k
        self.total_epochs = getattr(config, "method_epochs", config.epochs)
        
        # --- Modules ---
        # LM Part (MLP): 学习从 SBERT 特征直接预测标签
        self.model_lm = MLP(
            input_dim=self.feat_dim, 
            hidden_dim=config.hidden_dim, 
            output_dim=self.num_classes,
            num_layers=2,
            dropout=config.dropout,
            output_head=None  # <--- 关键！我们要的是 Logits 用来算 CrossEntropy，不是 Sigmoid
        ).to(self.device)
        
        # GSLM Part (GCN): 学习利用图结构预测标签
        self.model_gslm = GCN(
            in_feats=self.feat_dim,
            hidden_feats=config.hidden_dim,
            num_classes=self.num_classes,
            dropout_rate=config.dropout
        ).to(self.device)
        
        self.opt_lm = optim.Adam(self.model_lm.parameters(), lr=self.lr_lm, weight_decay=config.weight_decay)
        self.opt_gslm = optim.Adam(self.model_gslm.parameters(), lr=self.lr_gslm, weight_decay=config.weight_decay)
        
        self.purified_data = None

    def _get_preprocess_option(self, key, default=None):
        preprocess = getattr(self.config, "preprocess", None)
        if preprocess is not None and hasattr(preprocess, key):
            value = getattr(preprocess, key)
            if value is not None:
                return value
        return getattr(self.config, key, default)
    def _try_load_cleaned_features(self):
        path_cleaned_text = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.config.data_name,
            filename="x_text_cleaned.npy",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )
        ensure_artifact(
            path_cleaned_text,
            config=self.config,
            logger=self.logger,
            artifact_name="LangGSL cleaned text cache",
            prepare_hint=(
                "Please run `python textprocess/methods/langgsl_prep.py --data <data_name> --data_type <scenario> "
                "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode clean` first."
            ),
            generator=lambda: __import__(
                "textprocess.methods.langgsl_prep",
                fromlist=["run_cleaning"],
            ).run_cleaning(
                self.config.data_name,
                self.config.data_root,
                self.config.data_type,
                node_ratio=self.config.node_ratio,
                edge_ratio=self.config.edge_ratio,
                modify_ratio=self.config.modify_ratio,
                llm_model_path=self._get_preprocess_option("llm_model_path"),
            ),
        )

        cleaned_feature_path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.config.data_name,
            filename="x_cleaned.npy",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )
        ensure_artifact(
            cleaned_feature_path,
            config=self.config,
            logger=self.logger,
            artifact_name="LangGSL cleaned feature cache",
            prepare_hint=(
                "Please run `python textprocess/methods/langgsl_prep.py --data <data_name> --data_type <scenario> "
                "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode embed` first."
            ),
            generator=lambda: __import__(
                "textprocess.methods.langgsl_prep",
                fromlist=["run_cleaned_embedding"],
            ).run_cleaned_embedding(
                self.config.data_name,
                self.config.data_root,
                self.config.data_type,
                node_ratio=self.config.node_ratio,
                edge_ratio=self.config.edge_ratio,
                modify_ratio=self.config.modify_ratio,
                embedding_model_path=self._get_preprocess_option("embedding_model_path"),
                device=self.device,
                batch_size=self._get_preprocess_option("embedding_batch_size", 256),
            ),
        )

        if self.logger:
            self.logger.info(f"LangGSL: Loading cleaned features from {cleaned_feature_path}...")

        feat_np = np.load(cleaned_feature_path)
        self.dataset.x = torch.from_numpy(feat_np).float()
        self.dataset.num_features = self.dataset.x.shape[1]
        if self.logger:
            self.logger.info(f"LangGSL: Feature dimension updated to {self.dataset.num_features}")

    def get_initial_structure(self, features):
        """基于特征构建初始 kNN 图"""
        features_norm = F.normalize(features, p=2, dim=1)
        sim_matrix = torch.mm(features_norm, features_norm.t())
        
        # kNN
        adj = knn_graph(sim_matrix, self.k)
        
        # Symmetrize & Normalize for GCN
        adj_sym = symmetry(adj)
        adj_norm = normalize_dense(adj_sym, add_loop=True)
        return adj_norm, adj

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting LangGSL Mutual Training...")
        
        features = self.dataset.x.to(self.device)
        labels = self.dataset.y.to(self.device)
        
        # 准备 Mask
        train_idx = self.dataset.train_idx
        if isinstance(train_idx, list):
            train_idx = torch.tensor(train_idx, device=self.device)
        
        train_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        train_mask[train_idx] = True
        unlabeled_mask = ~train_mask
        
        # 1. 初始图结构
        curr_adj_norm, curr_adj_raw = self.get_initial_structure(features)
        curr_adj_norm = curr_adj_norm.to(self.device)
        
        lm_probs = None
        gslm_probs = None
        
        # 2. 互助训练循环
        for epoch in range(self.total_epochs):
            
            # --- Train LM (Student) ---
            self.model_lm.train()
            self.opt_lm.zero_grad()
            logits_lm = self.model_lm(features)
            
            loss_lm_sup = F.cross_entropy(logits_lm[train_idx], labels[train_idx])
            loss_distill = 0
            if gslm_probs is not None:
                # 蒸馏 GSLM 的知识
                loss_distill = F.kl_div(
                    F.log_softmax(logits_lm[unlabeled_mask], dim=1), 
                    gslm_probs[unlabeled_mask].detach(), 
                    reduction='batchmean'
                )
            loss_lm = (1 - self.alpha) * loss_lm_sup + self.alpha * loss_distill
            loss_lm.backward()
            self.opt_lm.step()
            
            # LM 预测 (用于指导 GSLM)
            self.model_lm.eval()
            with torch.no_grad():
                lm_probs = F.softmax(self.model_lm(features), dim=1)
            
            # --- Train GSLM (Teacher/Student) ---
            self.model_gslm.train()
            self.opt_gslm.zero_grad()
            logits_gslm = self.model_gslm(features, curr_adj_norm)
            
            loss_gslm_sup = F.cross_entropy(logits_gslm[train_idx], labels[train_idx])
            loss_pseudo = 0
            if lm_probs is not None:
                # 学习 LM 的预测
                loss_pseudo = F.kl_div(
                    F.log_softmax(logits_gslm[unlabeled_mask], dim=1), 
                    lm_probs[unlabeled_mask].detach(), 
                    reduction='batchmean'
                )
            loss_gslm = self.beta * loss_gslm_sup + (1 - self.beta) * loss_pseudo
            loss_gslm.backward()
            self.opt_gslm.step()
            
            # GSLM 预测 (用于指导 LM)
            self.model_gslm.eval()
            with torch.no_grad():
                gslm_probs = F.softmax(self.model_gslm(features, curr_adj_norm), dim=1)
            
            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: LM Loss {loss_lm.item():.4f}, GSLM Loss {loss_gslm.item():.4f}")

        # --- 保存结果 ---
        self.purified_data = deepcopy(self.dataset)
        
        # 保存结构 (CSR)
        adj_np = curr_adj_raw.cpu().numpy()
        self.purified_data.adj = sp.csr_matrix(adj_np)
        
        # 保存 Edge Index (kNN Sparsified)
        final_adj_sparse = knn_graph(curr_adj_raw, k=self.k)
        rows, cols = torch.nonzero(final_adj_sparse, as_tuple=True)
        self.purified_data.edge = EdgeStructure(rows.cpu(), cols.cpu())
        
        if self.logger: self.logger.info("LangGSL Training Finished.")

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
