import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pickle
from copy import deepcopy
import scipy.sparse as sp

# 复用 benchmark 通用组件
from utils.artifacts import ensure_artifact, resolve_artifact_path
from utils.utils import EdgeStructure, scipy_sparse_to_sparse_tensor, normalize_dense, symmetry
from task.link_prediction import link_prediction_task
from task.node_classification import node_classification_task
from task.node_clustering import node_clustering_task

# --- 核心组件 1: MoPE (Context-Aware Selector) ---
# 移植自官方 model.py 中的注意力机制

class ContextAwareSelector(nn.Module):
    """
    对应论文 4.1.3: 动态融合多个 Prompt Experts 的特征
    """
    def __init__(self, in_dim, n_experts, context_dim, temp=0.2):
        super(ContextAwareSelector, self).__init__()
        self.temp = temp
        self.n_experts = n_experts
        
        # W1: 用于计算基础注意力 (Eq 3)
        # 官方实现通常是一个 Linear 层将 feature 映射到 1 维或者 attention 维度
        self.W1 = nn.Linear(in_dim, 1, bias=False)
        
        # Context Prompt Embedding 
        # 论文中 Context 是由 Expert 类型和节点度数决定的。
        # 这里简化为每个 Expert 有一个可学习的 Context 向量。
        self.expert_context = nn.Parameter(torch.FloatTensor(n_experts, context_dim))
        
        # W2: 用于结合 Context 的注意力 (Eq 4)
        self.W2 = nn.Linear(in_dim, context_dim, bias=False)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.expert_context)
        nn.init.xavier_uniform_(self.W2.weight)

    def forward(self, x_experts):
        """
        Input: x_experts [N, n_experts, feat_dim]
        Output: x_aug [N, feat_dim]
        """
        N, n_exp, d = x_experts.shape
        
        # 1. Base Attention (Eq 3)
        # x_experts: [N, n_exp, d] -> W1 -> [N, n_exp, 1]
        attn_base = self.W1(x_experts).squeeze(-1) / self.temp
        
        # 2. Context Attention (Eq 4)
        # Context 交互: W2(x) 与 expert_context 点积
        # x_experts -> W2 -> [N, n_exp, context_dim]
        x_proj = self.W2(x_experts) 
        
        # expert_context: [n_exp, context_dim] -> [1, n_exp, context_dim]
        ctx = self.expert_context.unsqueeze(0).expand(N, -1, -1)
        
        # Dot product: [N, n_exp]
        attn_context = (x_proj * ctx).sum(dim=-1) / self.temp
        
        # 3. Final Attention (Eq 5)
        attn_logits = attn_base + attn_context
        attn_weights = F.softmax(attn_logits, dim=1) # [N, n_exp]
        
        # Weighted Sum
        # [N, n_exp, 1] * [N, n_exp, d] -> sum dim 1 -> [N, d]
        x_aug = (attn_weights.unsqueeze(-1) * x_experts).sum(dim=1)
        
        return x_aug

# --- 核心组件 2: Collaborative Edge Modifier ---
# 移植并简化自官方的数据预处理逻辑

def collaborative_edge_modification(adj, features, add_ratio, del_ratio, device):
    """
    利用结构和文本的相似度来加边/删边

    TODO:
    论文版应改为消费 `gaugllm_edge_actions.npy`，
    而不是在 baseline 内部用余弦相似度直接全图扫描。
    """
    num_nodes = features.shape[0]
    
    # 1. 计算文本相似度 (Semantic Similarity)
    feat_norm = F.normalize(features, p=2, dim=1)
    sim_text = torch.mm(feat_norm, feat_norm.t()) # (N, N)
    
    # 2. 处理邻接矩阵 (Structure)
    if sp.issparse(adj):
        # 注意：大图可能 OOM，这里假设是 Cora/Citeseer 级别
        adj_dense = torch.FloatTensor(adj.todense()).to(device)
    else:
        adj_dense = adj if torch.is_tensor(adj) else torch.tensor(adj, device=device)
        
    existing_edges = adj_dense.bool()
    # 排除自环
    existing_edges.fill_diagonal_(False)
    num_edges = existing_edges.sum().item() / 2
    
    # --- Edge Deletion ---
    # 删除那些“结构上相连但文本很不相似”的边
    scores_del = sim_text.clone()
    scores_del[~existing_edges] = float('inf') # 忽略非边
    
    num_del = int(num_edges * del_ratio)
    # 找相似度最小的边
    flat_scores = scores_del.view(-1)
    # largest=False 取最小
    vals, indices = torch.topk(flat_scores, k=int(num_del * 2), largest=False) 
    
    del_mask = torch.ones_like(adj_dense)
    row_del = indices // num_nodes
    col_del = indices % num_nodes
    del_mask[row_del, col_del] = 0
    
    # --- Edge Addition ---
    # 添加那些“结构上不连但文本很相似”的边
    potential_edges = ~existing_edges
    potential_edges.fill_diagonal_(False)
    
    scores_add = sim_text.clone()
    scores_add[~potential_edges] = float('-inf') # 忽略已存在的边
    
    num_add = int(num_edges * add_ratio)
    # 找相似度最大的边
    vals, indices = torch.topk(scores_add.view(-1), k=int(num_add * 2), largest=True)
    
    row_add = indices // num_nodes
    col_add = indices % num_nodes
    
    # 更新 Adj
    new_adj = adj_dense * del_mask
    new_adj[row_add, col_add] = 1.0
    
    # 保证对称和自环
    new_adj = (new_adj + new_adj.t()) > 0
    new_adj = new_adj.float()
    new_adj.fill_diagonal_(1.0)
    
    return new_adj


def apply_edge_actions(adj, edge_actions, device):
    """Apply precomputed GAugLLM edge actions to build an augmented adjacency."""
    if sp.issparse(adj):
        adj_dense = torch.FloatTensor(adj.todense()).to(device)
    else:
        adj_dense = adj if torch.is_tensor(adj) else torch.tensor(adj, device=device)

    for u, v, action in edge_actions:
        u = int(u)
        v = int(v)
        if action == 1:
            adj_dense[u, v] = 1.0
            adj_dense[v, u] = 1.0
        elif action == -1:
            adj_dense[u, v] = 0.0
            adj_dense[v, u] = 0.0

    adj_dense = (adj_dense + adj_dense.t()) > 0
    adj_dense = adj_dense.float()
    adj_dense.fill_diagonal_(1.0)
    return adj_dense

# --- 主类 GAugLLM ---

class GAugLLM(nn.Module):
    def __init__(self, config, dataset, logger):
        super(GAugLLM, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset

        self.num_nodes = dataset.num_node

        # Params
        self.lr = config.gaugllm_lr
        self.n_experts = config.gaugllm_n_experts
        self.context_dim = config.gaugllm_context_dim
        self.temp = config.gaugllm_temp
        
        self.add_ratio = config.gaugllm_add_ratio
        self.del_ratio = config.gaugllm_del_ratio
        self.sample_ratio = config.gaugllm_sample_ratio
        
        self.epochs = getattr(config, "method_epochs", config.epochs)

        self.expert_embeddings = self._try_load_expert_embeddings()
        if self.expert_embeddings is not None:
            self.feat_dim = self.expert_embeddings.shape[-1]
        else:
            self.feat_dim = dataset.num_features
        
        # MoPE Module
        self.mope = ContextAwareSelector(self.feat_dim, self.n_experts, self.context_dim, self.temp).to(self.device)
        
        # Optimizer for MoPE
        self.optimizer = optim.Adam(self.mope.parameters(), lr=self.lr)
        
        self.purified_data = None

    def _get_preprocess_option(self, key, default=None):
        preprocess = getattr(self.config, "preprocess", None)
        if preprocess is not None and hasattr(preprocess, key):
            value = getattr(preprocess, key)
            if value is not None:
                return value
        return getattr(self.config, key, default)

    def _build_expert_generator(self):
        return lambda: __import__(
            "textprocess.methods.gaugllm_prep",
            fromlist=["prepare_gaugllm_experts"]
        ).prepare_gaugllm_experts(
            self.config.data_name,
            data_root=self.config.data_root,
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
            llm_model_path=self._get_preprocess_option("llm_model_path"),
            embedding_model_path=self._get_preprocess_option("embedding_model_path"),
            batch_size=self._get_preprocess_option("llm_batch_size", 4),
            device=self.device,
            embedding_batch_size=self._get_preprocess_option("embedding_batch_size", 256),
        )

    def _try_load_expert_embeddings(self):
        experts_path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.config.data_name,
            filename="gaugllm_experts.pkl",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )

        try:
            ensure_artifact(
                experts_path,
                config=self.config,
                logger=self.logger,
                artifact_name="GAugLLM expert cache",
                prepare_hint=(
                    "Please run `python textprocess/methods/gaugllm_prep.py --data <data_name> --data_type <scenario> "
                    "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode prepare` first."
                ),
                generator=self._build_expert_generator(),
            )
        except FileNotFoundError:
            if self.logger:
                self.logger.warning(
                    "GAugLLM: expert artifact is missing. Falling back to simulated experts."
                )
            return None

        with open(experts_path, "rb") as file:
            payload = pickle.load(file)

        embeddings = payload.get("embeddings")
        if embeddings is None:
            raise ValueError(
                "GAugLLM expert artifact exists but contains no embeddings. "
                "Please run gaugllm_prep.py with --mode embed_texts or --mode prepare."
            )

        embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        if embeddings.dim() != 3:
            raise ValueError(
                f"GAugLLM expert embeddings must have shape [N, E, D], got {tuple(embeddings.shape)}."
            )
        if embeddings.shape[0] != self.num_nodes:
            raise ValueError(
                f"GAugLLM expert embeddings node count mismatch: expected {self.num_nodes}, got {embeddings.shape[0]}."
            )

        if self.logger:
            self.logger.info(
                f"GAugLLM: Loading expert embeddings from {experts_path}"
            )
        return embeddings.to(self.device)

    def _build_edge_action_generator(self):
        return lambda: __import__(
            "textprocess.methods.gaugllm_prep",
            fromlist=["run_edge_actions"]
        ).run_edge_actions(
            self.config.data_name,
            data_root=self.config.data_root,
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
            llm_model_path=self._get_preprocess_option("llm_model_path"),
            batch_size=self._get_preprocess_option("edge_batch_size", 16),
            k_candidates=self._get_preprocess_option("k_candidates", 10),
            sample_ratio=self.sample_ratio,
            seed=self._get_preprocess_option("seed", 0),
        )

    def _try_load_edge_actions(self):
        action_path = resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.config.data_name,
            filename="gaugllm_edge_actions.npy",
            data_type=self.config.data_type,
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )

        try:
            ensure_artifact(
                action_path,
                config=self.config,
                logger=self.logger,
                artifact_name="GAugLLM edge-action cache",
                prepare_hint=(
                    "Please run `python textprocess/methods/gaugllm_prep.py --data <data_name> --data_type <scenario> "
                    "--node_ratio <node_ratio> --edge_ratio <edge_ratio> --modify_ratio <modify_ratio> --mode prepare` first."
                ),
                generator=self._build_edge_action_generator(),
            )
        except FileNotFoundError:
            if self.logger:
                self.logger.warning(
                    "GAugLLM: edge-action artifact is missing. Falling back to similarity-based structure modification."
                )
            return None

        edge_actions = np.load(action_path, allow_pickle=True)
        if self.logger:
            self.logger.info(
                f"GAugLLM: Loading edge actions from {action_path}"
            )
        return edge_actions

    def _get_experts(self, x):
        """
        核心适配逻辑：
        1. 未来应优先加载 `gaugllm_experts.pkl` 中的 RAW/IDR/SAR/SAS experts。
        2. 如果没有，使用 Augmentation 模拟 Experts。
        """
        if self.expert_embeddings is not None:
            experts = self.expert_embeddings
            if experts.shape[1] >= self.n_experts:
                return experts[:, :self.n_experts, :]

            pad_count = self.n_experts - experts.shape[1]
            raw_pad = x.unsqueeze(1).expand(-1, pad_count, -1)
            return torch.cat([experts, raw_pad], dim=1)
        
        # 模拟模式 (Simulation Mode)
        experts = [x] # Raw
        
        # Expert 2: Dropout (模拟信息丢失)
        experts.append(F.dropout(x, p=0.2, training=True))
        
        # Expert 3: Noise (模拟语义漂移)
        noise = torch.randn_like(x) * 0.1
        experts.append(x + noise)
        
        # Expert 4: Mask (模拟不同关注点)
        mask = torch.rand_like(x) > 0.3
        experts.append(x * mask.float())
        
        # 补齐或截断
        if len(experts) < self.n_experts:
            for _ in range(self.n_experts - len(experts)):
                experts.append(x)
        
        return torch.stack(experts[:self.n_experts], dim=1) # [N, n_experts, D]

    def train(self, debug=False):
        if self.logger: self.logger.info("Starting GAugLLM Structure & Feature Augmentation...")
        
        features = self.dataset.x.to(self.device)
        
        # 1. Structure Augmentation (Collaborative Edge Modifier)
        # 这是一个一次性的优化过程 (Pre-computation)
        if self.logger: self.logger.info("Running Collaborative Edge Modifier...")

        edge_actions = self._try_load_edge_actions()
        if edge_actions is not None:
            aug_adj = apply_edge_actions(
                self.dataset.adj,
                edge_actions,
                self.device,
            )
        else:
            aug_adj = collaborative_edge_modification(
                self.dataset.adj, features,
                add_ratio=self.add_ratio,
                del_ratio=self.del_ratio,
                device=self.device
            )
        
        # 2. Feature Augmentation Training (MoPE)
        # 我们需要训练 MoPE 的权重 W1, W2，使得融合后的特征既包含原信息又适应图结构
        # 这里使用一个简单的重构损失作为 Proxy Task
        
        self.mope.train()
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            
            # 生成多视角特征
            x_experts = self._get_experts(features)
            
            # 融合
            x_aug = self.mope(x_experts)
            
            # Loss: 融合特征应尽可能逼近原始特征(保真)，同时利用Attention机制去噪
            # 在原论文中，这是配合 GCL loss 端到端训练的。
            # 在 GSL Benchmark 拆分模式下，我们用 MSE 预热它。
            loss = F.mse_loss(x_aug, features)
            
            loss.backward()
            self.optimizer.step()
            
            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch}: MoPE Loss {loss.item():.4f}")

        # 3. Generate Final Data
        self.mope.eval()
        with torch.no_grad():
            x_experts = self._get_experts(features)
            final_features = self.mope(x_experts)

        # 封装
        self.purified_data = deepcopy(self.dataset)
        self.purified_data.x = final_features.cpu()
        
        final_adj_np = aug_adj.cpu().numpy()
        self.purified_data.adj = sp.csr_matrix(final_adj_np)
        
        # 适配 GAT/SAGE
        rows, cols = torch.nonzero(aug_adj, as_tuple=True)
        self.purified_data.edge = EdgeStructure(rows.cpu(), cols.cpu())
        
        if self.logger: self.logger.info(f"GAugLLM Finished. Final Edges: {len(rows)}")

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
