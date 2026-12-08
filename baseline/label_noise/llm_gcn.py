import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
import pickle

from backbone.gcn import GCN
from utils.artifacts import ensure_artifact, resolve_artifact_path
from utils.utils import accuracy

# ==========================================
# 辅助模块：动态稀疏矩阵归一化
# ==========================================
def normalize_sparse_adj(edge_index, edge_weight, num_nodes, device):
    """动态给边加上自环，并计算对称归一化邻接矩阵 D^{-0.5} A D^{-0.5}"""
    loop_index = torch.arange(num_nodes, device=device).unsqueeze(0).repeat(2, 1)
    loop_weight = torch.ones(num_nodes, device=device)
    
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=device)
        
    edge_index = torch.cat([edge_index, loop_index], dim=1)
    edge_weight = torch.cat([edge_weight, loop_weight], dim=0)
    
    adj = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes)).coalesce()
    indices = adj.indices()
    values = adj.values()
    
    row_sum = torch.zeros(num_nodes, device=device)
    row_sum.scatter_add_(0, indices[0], values)
    
    d_inv_sqrt = row_sum.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    
    norm_values = values * d_inv_sqrt[indices[0]] * d_inv_sqrt[indices[1]]
    return torch.sparse_coo_tensor(indices, norm_values, (num_nodes, num_nodes)).coalesce()

# ==========================================
# OpenRTAG 标准 Baseline Wrapper: LLM-GCN
# ==========================================
class LLM_GCN(nn.Module):
    """
    LLM-GESN 思想的 GCN 变体实现。
    利用离线预先调用 LLM 筛选并清洗的高置信度标签，
    覆盖原本数据集中的 Noisy Label，然后再训练 GCN。
    """
    def __init__(self, config, dataset,logger):
        super(LLM_GCN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes
        self.num_features = dataset.num_features
        
        # 1. 提取基础数据并转移到设备
        self.features = dataset.x.to(self.device)
        self.labels = dataset.y.clone().to(self.device) # 使用 clone，以便后续修改
        self.train_idx = torch.tensor(dataset.train_idx, dtype=torch.long, device=self.device)
        self.val_idx = torch.tensor(dataset.val_idx, dtype=torch.long, device=self.device)
        self.test_idx = torch.tensor(dataset.test_idx, dtype=torch.long, device=self.device)
        
        # 2. 提取原始边索引 (转为 2xE 格式)
        if sp.issparse(dataset.adj):
            adj_coo = dataset.adj.tocoo()
            self.edge_index = torch.stack([torch.tensor(adj_coo.row), torch.tensor(adj_coo.col)], dim=0).to(self.device)
        else:
            self.edge_index = dataset.adj._indices().to(self.device)
            
        # 预计算归一化的邻接矩阵 (全程不变)
        self.norm_adj = normalize_sparse_adj(self.edge_index, None, self.num_nodes, self.device)

        # === 核心步骤：LLM 标签注入 (Label Rectification) ===
        self._inject_llm_labels()

        # 3. 初始化 GCN 主干
        # 这里为了保持纯粹性，我们依然使用基于梯度的 GCN，而非论文里需要特殊优化的 GESN
        self.model = GCN(
            in_feats=self.num_features, 
            hidden_feats=config.hidden_dim, 
            num_classes=self.num_classes, 
            dropout_rate=config.dropout
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        self.loss_fn = nn.CrossEntropyLoss()
        
        self.best_model_wts = None
        self.final_pred = None

    def _get_preprocess_option(self, key, default=None):
        preprocess = getattr(self.config, "preprocess", None)
        if preprocess is not None and hasattr(preprocess, key):
            value = getattr(preprocess, key)
            if value is not None:
                return value
        return getattr(self.config, key, default)

    def _inject_llm_labels(self):
        """
        读取预先生成的 llm_rectified_labels.pkl，
        用高置信度的纯净标签替换掉训练集中的噪声标签。
        """
        # 构建预期存放 pkl 文件的路径
        # 注意：这里假设预处理脚本将文件放在了对应数据集的 processed 目录下
        data_name = getattr(self.config, 'data_name', self.dataset.name)
        pkl_path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=data_name,
            filename="llm_rectified_labels.pkl",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )
        
        try:
            ensure_artifact(
                pkl_path,
                config=self.config,
                logger=self.logger,
                artifact_name="LLM_GCN rectified label cache",
                prepare_hint=(
                    "Please run `python textprocess/methods/llm_label_prep.py --data <data_name> --data_type <scenario> "
                    "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode prepare` first."
                ),
                generator=lambda: __import__(
                    "textprocess.methods.llm_label_prep",
                    fromlist=["run_label_rectification"]
                ).run_label_rectification(
                    data_name,
                    self.config.data_root,
                    self.config.data_type,
                    budget=self._get_preprocess_option("budget", 500),
                    node_ratio=self.config.node_ratio,
                    edge_ratio=self.config.edge_ratio,
                    modify_ratio=self.config.modify_ratio,
                    llm_model_path=self._get_preprocess_option("llm_model_path"),
                    batch_size=self._get_preprocess_option("llm_batch_size", 2),
                ),
            )
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error preparing LLM labels: {str(e)}")
            raise

        try:
            with open(pkl_path, 'rb') as f:
                llm_labels_dict = pickle.load(f)
            
            if self.logger:
                self.logger.info(f"Loaded {len(llm_labels_dict)} LLM-rectified labels from {pkl_path}.")
                
            # 统计成功替换的标签数量
            replaced_count = 0
            
            # 将字典应用到 self.labels 张量上
            # 遍历字典，如果该节点属于 train_idx (我们只修正训练集)，则替换其标签
            train_idx_set = set(self.train_idx.cpu().numpy())
            
            for node_id_str, clean_label in llm_labels_dict.items():
                node_id = int(node_id_str)
                if node_id in train_idx_set:
                    # 强行覆盖标签
                    if self.labels[node_id].item() != clean_label:
                        self.labels[node_id] = clean_label
                        replaced_count += 1
                        
            if self.logger:
                self.logger.info(f"Successfully rectified {replaced_count} noisy labels in the training set.")
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error loading LLM labels: {str(e)}. Proceeding with original noisy labels.")

    def train(self, debug=False):
        if self.logger:
            self.logger.info("Starting LLM-GCN Training...")
            
        best_val_acc = 0.0

        for epoch in range(self.config.epochs):
            self.model.train()
            self.optimizer.zero_grad()

            # 前向传播 (此时使用的是经过 LLM 净化过的标签)
            logits = self.model(self.features, self.norm_adj)
            
            # 分类损失 (仅在训练集上计算)
            loss_train = self.loss_fn(logits[self.train_idx], self.labels[self.train_idx])
            
            loss_train.backward()
            self.optimizer.step()

            # --- 验证阶段 ---
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(self.features, self.norm_adj)
                val_acc = accuracy(val_logits[self.val_idx], self.labels[self.val_idx])

            # 保存最优模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                import copy
                self.best_model_wts = copy.deepcopy(self.model.state_dict())

            if debug and epoch % 10 == 0 and self.logger:
                train_acc = accuracy(logits[self.train_idx], self.labels[self.train_idx])
                self.logger.info(f"Epoch {epoch:04d} | Loss_cls: {loss_train.item():.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        # 训练结束，加载最优权重进行最终推理
        if self.best_model_wts is not None:
             self.model.load_state_dict(self.best_model_wts)
        self.model.eval()
        with torch.no_grad():
            self.final_pred = self.model(self.features, self.norm_adj)

        if self.logger:
            self.logger.info("LLM-GCN Training Finished.")

    def evaluation(self, task_type=None, backbone_type=None):
        if self.final_pred is None:
            raise RuntimeError("Please call train() before evaluation().")
        task_type = task_type or self.config.task
        if task_type != 'node_classification':
            raise NotImplementedError(f"Task type {task_type} is not supported.")

        # 测试集准确率依然是对齐真实的标签计算
        test_acc = accuracy(self.final_pred[self.test_idx], self.dataset.y.to(self.device)[self.test_idx])
        if self.logger:
            self.logger.info(f"LLM-GCN Test Accuracy: {test_acc:.2f}%")
            
        return test_acc
