import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from copy import deepcopy
from scipy.sparse import csr_matrix

from backbone.mlp import MLP
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task
from utils.artifacts import ensure_artifact, resolve_artifact_path
from utils.utils import EdgeStructure

class LLM4RGNN(nn.Module):
    def __init__(self, config, dataset,logger):
        super(LLM4RGNN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        self.data_name = config.data_name
        # Features are prepared in load_data from processed/x*.npy.

        self.num_nodes = dataset.num_node
        self.feat_dim = dataset.num_features # 这里的维度已经是更新后的了 (e.g. 384)
        
        # LLM4RGNN 特定超参数
        self.beta = config.llm4rgnn_beta
        self.gamma = config.llm4rgnn_gamma
        self.k = config.llm4rgnn_k
        self.hidden_dim = config.llm4rgnn_hidden_dim
        self.lr_edge = config.lr_edge
        
        # 初始化 Edge Predictor (MLP)
        # 输入维度是 2 * feat_dim (拼接两个节点)
        # output_head='sigmoid' 确保输出概率 [0,1]
        self.edge_predictor = MLP(
            input_dim=self.feat_dim * 2, 
            hidden_dim=self.hidden_dim, 
            output_dim=1,
            output_head='sigmoid' 
        ).to(self.device)
        
        self.purified_data = None 

    def _get_preprocess_option(self, key, default=None):
        preprocess = getattr(self.config, "preprocess", None)
        if preprocess is not None and hasattr(preprocess, key):
            value = getattr(preprocess, key)
            if value is not None:
                return value
        return getattr(self.config, key, default)
    def _prepare_predictor_data(self):
        """
        准备 MLP 训练数据，并根据 Beta 阈值进行第一轮剪枝 (Pruning)
        """
        # 加载离线 LLM 推理结果
        path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.data_name,
            filename="edge_relevance.npy",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )

        try:
            ensure_artifact(
                path,
                config=self.config,
                logger=self.logger,
                artifact_name="LLM4RGNN edge relevance cache",
                prepare_hint=(
                    "Please run `python textprocess/methods/llm4rgnn_prep.py --data <data_name> --data_type <scenario> "
                    "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode prepare` first."
                ),
                generator=lambda: __import__(
                    "textprocess.methods.llm4rgnn_prep",
                    fromlist=["run_edge_scoring"]
                ).run_edge_scoring(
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
        except ImportError:
            raise ImportError("Could not import run_llm4rgnn_prep. Please check file path.")
        except Exception as e:
            raise RuntimeError(f"LLM4RGNN preprocessing failed: {e}")

        edge_relevance_list = np.load(path, allow_pickle=True)
        random.shuffle(edge_relevance_list)
        
        sample_size = int(len(edge_relevance_list) * 0.2)
        training_indices = set(range(sample_size))

        feature_pairs = []
        labels = []
        clean_edges = [] 

        # 1. 处理 LLM 分数数据
        x = self.dataset.x.to(self.device)

        for idx, item in enumerate(edge_relevance_list):
            u, v = item['edge']
            score = item['relevance_score']
            
            if score > self.beta:
                clean_edges.append([u, v])
            
            if idx in training_indices:
                feat_pair = torch.cat((x[u], x[v]))
                feature_pairs.append(feat_pair)
                labels.append(1.0 if score > 4 else 0.0)

        # 2. 负采样 (平衡 MLP 训练集)
        pos_count = sum(labels)
        neg_count = len(labels) - pos_count
        train_idx = list(self.dataset.train_idx)
        
        while neg_count < pos_count:
            u, v = random.sample(train_idx, 2)
            y_u = self.dataset.y[u].item()
            y_v = self.dataset.y[v].item()
            
            if y_u == y_v: 
                continue
            
            feature_pairs.append(torch.cat((x[u], x[v])))
            labels.append(0.0)
            neg_count += 1
            
        X = torch.stack(feature_pairs).float().to(self.device)
        y = torch.tensor(labels, dtype=torch.float32, device=self.device).unsqueeze(1) # [N, 1]
        
        clean_edge_index = (
            torch.tensor(clean_edges, dtype=torch.long).t()
            if clean_edges else torch.empty((2, 0), dtype=torch.long)
        )
        
        return X, y, clean_edge_index

    def _train_predictor(self, X, y):
        """ 训练 MLP Edge Predictor """
        optimizer = optim.Adam(self.edge_predictor.parameters(), lr=self.lr_edge)
        criterion = nn.BCELoss()

        num_samples = X.shape[0]
        if num_samples < 2:
            raise ValueError("LLM4RGNN requires at least 2 predictor samples.")

        indices = torch.randperm(num_samples, device=self.device)
        split = max(1, int(num_samples * 0.8))
        if split >= num_samples:
            split = num_samples - 1

        train_idx = indices[:split]
        val_idx = indices[split:]
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[val_idx], y[val_idx]
        
        best_acc = 0
        patience = 20
        counter = 0

        for epoch in range(200): # Epoch 可配置
            self.edge_predictor.train()
            optimizer.zero_grad()
            out = self.edge_predictor(X_train)
            loss = criterion(out, y_train)
            loss.backward()
            optimizer.step()

            # 简单验证
            self.edge_predictor.eval()
            with torch.no_grad():
                val_out = self.edge_predictor(X_test)
                pred = (val_out > 0.5).float()
                acc = (pred == y_test).float().mean().item()
            
            if acc > best_acc:
                best_acc = acc
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    break
        
        if self.logger:
            self.logger.info(f"Edge Predictor Trained. Best Val Acc: {best_acc:.2f}")

    def _grafting(self, clean_edge_index):
        """ 
        利用训练好的 Predictor 补全边 (Grafting)
        使用余弦相似度生成候选集，再用 MLP 过滤
        """
        self.edge_predictor.eval()
        x = self.dataset.x.to(self.device)
        
        # 1. 候选生成 (Candidate Generation)
        x_norm = F.normalize(x, p=2, dim=1)
        sim_matrix = torch.mm(x_norm, x_norm.t())
        sim_matrix.fill_diagonal_(-1)
        
        topk_vals, topk_indices = torch.topk(sim_matrix, k=self.k * 2, dim=1)
        
        row_indices = torch.arange(self.num_nodes, device=self.device).unsqueeze(1).expand(-1, self.k * 2).flatten()
        col_indices = topk_indices.flatten()
        
        # 2. MLP 精筛
        # 构造输入
        feat_u = x[row_indices]
        feat_v = x[col_indices]
        mlp_input = torch.cat((feat_u, feat_v), dim=1)
        
        with torch.no_grad():
            scores = self.edge_predictor(mlp_input).squeeze() # [N * 2K]
        
        # 3. 阈值过滤 (Gamma) & Top-K 截断
        mask = scores > self.gamma
        
        valid_rows = row_indices[mask]
        valid_cols = col_indices[mask]
        
        # 再次 Top-K (基于 MLP 分数)
        
        new_edges = torch.stack([valid_rows, valid_cols], dim=0).cpu()
        
        # 4. 合并 Clean Edges 和 New Edges
        if clean_edge_index.shape[1] > 0:
            final_edges = torch.cat([clean_edge_index, new_edges], dim=1)
        else:
            final_edges = new_edges
            
        # 转无向 & 去重
        final_edges = torch.cat([final_edges, torch.flip(final_edges, [0])], dim=1)
        final_edges = torch.unique(final_edges, dim=1)
        
        return final_edges

    def train(self, debug=True):

        if debug and self.logger:
            self.logger.info("Starting LLM4RGNN Structure Learning...")

        # Step 1: 准备数据 & Pruning
        X, y, clean_edge_index = self._prepare_predictor_data()
        
        # Step 2: 训练 Predictor
        self._train_predictor(X, y)
        
        # Step 3: Grafting (补全)
        final_edge_index = self._grafting(clean_edge_index)
        
        # Step 4: 构造 Purified Data 对象，供 evaluation 使用
        self.purified_data = deepcopy(self.dataset)
        
        # 构造 CSR Matrix (供 GCN 使用)
        final_edge_index = final_edge_index.long().cpu()
        row, col = final_edge_index.numpy()
        data = np.ones(len(row))
        new_adj = csr_matrix((data, (row, col)), shape=(self.num_nodes, self.num_nodes))
        self.purified_data.adj = new_adj
        
        # 构造 Edge Object (供 GAT/SAGE 使用)
        self.purified_data.edge = EdgeStructure(
            final_edge_index[0].clone(),
            final_edge_index[1].clone(),
        )
        
        if self.logger:
            self.logger.info(f"Structure Learning Finished. Final Edges: {final_edge_index.shape[1]}")

    def evaluation(self, task_type=None, backbone_type=None):
        if self.purified_data is None:
            raise RuntimeError("Model has not been trained yet. Call .train() first.")
        
        task_type = task_type or self.config.task
        backbone_type = (backbone_type or self.config.backbone).lower()
        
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
