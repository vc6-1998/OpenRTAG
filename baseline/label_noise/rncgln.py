import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp

from utils.utils import accuracy
from task.node_classification import node_classification_task

# ==========================================
# 1. 核心网络模块 (从 RNCGLN.py 移植并适配)
# ==========================================
class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.size = d_model
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
               / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

class EfficientAttention(nn.Module):
    """线性复杂度的自注意力机制"""
    def __init__(self, in_channels, key_channels, head_count, value_channels):
        super().__init__()
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels

        self.keys = nn.Linear(in_channels, key_channels)
        self.queries = nn.Linear(in_channels, key_channels)
        self.values = nn.Linear(in_channels, value_channels)
        self.reprojection = nn.Linear(key_channels, key_channels)

    def forward(self, input_):
        keys = self.keys(input_)
        queries = self.queries(input_)
        values = self.values(input_)
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count

        attended_values = []
        for i in range(self.head_count):
            key = F.softmax(keys[:, i * head_key_channels: (i + 1) * head_key_channels], dim=0)
            query = F.softmax(queries[:, i * head_key_channels: (i + 1) * head_key_channels], dim=1)
            value = values[:, i * head_value_channels: (i + 1) * head_value_channels]
            context = key.transpose(0, 1) @ value
            attended_value = query @ context
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1)
        attention = self.reprojection(aggregated_values)
        return attention

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.effectattn = EfficientAttention(in_channels=d_model, key_channels=d_model, head_count=heads, value_channels=d_model)
        self.ff = FeedForward(d_model, dropout=dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        x2 = self.norm_1(x)
        x_pre = self.effectattn(x2)
        x = x + x_pre
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.ff(x2))
        return x

def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

def get_feature_dis(x):
    """计算节点对之间的余弦相似度并消除自环"""
    x_dis = x @ x.T
    mask = torch.eye(x_dis.shape[0], device=x.device)
    x_sum = torch.sum(x**2, 1).reshape(-1, 1)
    x_sum = torch.sqrt(x_sum).reshape(-1, 1)
    x_sum = x_sum @ x_sum.T
    x_dis = (1 - mask) * x_dis * (x_sum**(-1) + 1e-8) # 加1e-8防止除0
    return x_dis

def get_A_r(adj_dense, r):
    """计算 r-hop 邻接矩阵 (要求输入为稠密矩阵)"""
    adj_label = adj_dense
    for _ in range(r - 1):
        adj_label = adj_label @ adj_dense
    return adj_label

def Ncontrast(x_dis, adj_label, tau=1, train_index_sort=None):
    """图对比损失 (InfoNCE)"""
    x_dis = torch.exp(tau * x_dis)
    x_dis_sum_mid = torch.sum(x_dis, 1)
    x_dis_sum_pos_mid = torch.sum(x_dis * adj_label, 1)
    
    x_dis_sum = x_dis_sum_mid[train_index_sort]
    x_dis_sum_pos = x_dis_sum_pos_mid[train_index_sort]
    
    # 避免 log(0) 导致 nan
    loss = -torch.log(x_dis_sum_pos * (x_dis_sum**(-1)) + 1e-8).mean()
    return loss

class RNCGLN_Core(nn.Module):
    """RNCGLN 的骨干网络 (MLP + Transformer)"""
    def __init__(self, ft_size, trans_dim, n_heads, n_class, Trans_layer_num=2, dropout_att=0.4, random_aug_feature=0.4):
        super(RNCGLN_Core, self).__init__()
        self.dropout = random_aug_feature
        self.Trans_layer_num = Trans_layer_num
        self.layers = get_clones(EncoderLayer(trans_dim, n_heads, dropout_att), Trans_layer_num)
        self.norm_input = Norm(ft_size)
        self.MLPfirst = nn.Linear(ft_size, trans_dim)
        self.MLPlast = nn.Linear(trans_dim, n_class)
        self.norm_layer = Norm(trans_dim)

    def forward(self, x_input):
        x_input = self.norm_input(x_input)
        x = self.MLPfirst(x_input)
        x = F.dropout(x, self.dropout, training=self.training)
        
        # 计算节点特征的相似度矩阵 (用于后续对比损失)
        x_dis = get_feature_dis(self.norm_layer(x))
        
        # 经过多层 Transformer 编码器提取全局结构
        for i in range(self.Trans_layer_num):
            x = self.layers[i](x)

        logits = F.relu(self.MLPlast(x))
        # 返回分类 logits，以及特征相似度矩阵
        return logits, x_dis

# ==========================================
# 2. OpenRTAG 标准 Baseline Wrapper
# ==========================================
class RNCGLN(nn.Module):
    def __init__(self, config, dataset,logger):
        super(RNCGLN, self).__init__()
        self.config = config
        self.device = config.device
        self.logger = logger
        self.dataset = dataset
        
        self.num_nodes = dataset.num_node
        self.num_classes = dataset.num_classes
        self.num_features = dataset.num_features
        
        # 提取数据并转移到设备
        self.features = dataset.x.to(self.device)
        self.labels = dataset.y.to(self.device)
        self.train_idx = torch.tensor(dataset.train_idx, device=self.device)
        self.val_idx = torch.tensor(dataset.val_idx, device=self.device)
        self.test_idx = torch.tensor(dataset.test_idx, device=self.device)
        
        # 处理邻接矩阵 (RNCGLN 依赖稠密矩阵计算多跳和相似度)
        # 警告：如果图很大(如 arxiv)，这里直接 to_dense() 会导致 OOM
        # 这是 RNCGLN 方法本身的局限性
        try:
            if sp.issparse(dataset.adj):
                adj_dense = torch.tensor(dataset.adj.todense(), dtype=torch.float32).to(self.device)
            else:
                adj_dense = torch.tensor(dataset.adj, dtype=torch.float32).to(self.device)
            # 添加自环
            self.adj_dense = adj_dense + torch.eye(self.num_nodes, device=self.device)
            self.adj_dense = torch.clamp(self.adj_dense, 0.0, 1.0)
        except RuntimeError as e:
            if self.logger:
                self.logger.error("RNCGLN requires dense adjacency matrix which causes OOM on large graphs.")
            raise e

        # 初始化超参数
        self.tau = config.rncgln_tau
        self.order = config.rncgln_order
        self.r1 = config.rncgln_r1
        self.is_gra_noise = config.rncgln_is_gra_noise
        self.p_sel_onehot = config.rncgln_p_sel_onehot
        self.p_sel = config.rncgln_p_sel
        self.p_gra_sel = config.rncgln_p_gra_sel
        self.warmup_num = config.rncgln_warmup_num

        # 实例化核心模型
        self.model = RNCGLN_Core(
            ft_size=self.num_features,
            trans_dim=config.rncgln_trans_dim,
            n_heads=config.rncgln_n_heads,
            n_class=self.num_classes,
            Trans_layer_num=config.rncgln_Trans_layer_num,
            dropout_att=config.rncgln_dropout_att,
            random_aug_feature=config.rncgln_random_aug_feature
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        self.loss_fn = nn.CrossEntropyLoss()
        
        # 存储最优预测结果供 evaluation 调用
        self.final_pred = None

    def train(self, debug=False):
        if self.logger:
            self.logger.info("Starting RNCGLN Training...")

        # 打印传给 RNCGLN 的特征 x 的诊断信息
        print(f"--- Data Probe ---")
        print(f"Shape of x: {self.features.shape}")
        print(f"Type of x: {self.features.dtype}")
        print(f"Max value in x: {self.features.max().item():.4f}")
        print(f"Min value in x: {self.features.min().item():.4f}")
        print(f"Mean value in x: {self.features.mean().item():.4f}")
        print(f"Sparsity of x: {(self.features == 0).float().mean().item() * 100:.2f}%")
        print(f"------------------")
        
        # 1. 准备 One-Hot 标签；后续会在 self-improvement 阶段动态替换
        ones = torch.eye(self.num_classes, device=self.device)
        current_targets = ones.index_select(0, self.labels)
        
        # 2. 计算训练集的 Boolean Mask (标记未被选中的节点)
        train_all_pos_bool = torch.ones(self.num_nodes, dtype=torch.bool, device=self.device)
        train_unsel = torch.cat([self.val_idx, self.test_idx], dim=0)
        train_all_pos_bool[train_unsel] = False
        
        # 当前活动的训练索引 (会动态扩充)
        current_train_idx = self.train_idx.clone()

        # 3. 获取多跳图邻接矩阵 (Local Graph Learning)
        adj_label = get_A_r(self.adj_dense, self.order)
        
        PP = 0
        best_val_acc = 0.0
        best_model_wts = copy.deepcopy(self.model.state_dict())

        for epoch in range(self.config.epochs):
            self.model.train()
            self.optimizer.zero_grad()

            # 前向传播：获得分类 logits 和特征相似度
            logits, x_dis = self.model(self.features)
            probs = F.softmax(logits, dim=1)
            
            # 分类损失 (仅在当前激活的训练集上计算)
            active_labels = current_targets[current_train_idx].argmax(dim=1)
            loss_cla = F.cross_entropy(logits[current_train_idx], active_labels)

            # 图对比损失 (Graph Contrastive Loss)
            max_va_pos = probs.max(1)[0]
            max_va_pos_index = max_va_pos >= PP
            
            # 只有满足高置信度的节点才参与计算对比损失
            loss_Ncontrast = Ncontrast(x_dis, adj_label, tau=self.tau, train_index_sort=max_va_pos_index)
            
            # 总损失
            loss_train = loss_cla + self.r1 * loss_Ncontrast
            
            loss_train.backward()
            self.optimizer.step()

            # --- Validation 阶段 ---
            self.model.eval()
            with torch.no_grad():
                val_logits, _ = self.model(self.features)
                val_acc = accuracy(val_logits[self.val_idx], self.labels[self.val_idx])

            # 保存最优模型
            is_best = False
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_wts = copy.deepcopy(self.model.state_dict())
                is_best = True

            # --- 标签和图自我提升阶段 (Self-Improvement) ---
            if epoch > self.warmup_num:
                better_inex = 1
                
                # 1. Label Self-Improvement (伪标签与训练集扩充)
                with torch.no_grad():
                    refined_logits, _ = self.model(self.features)
                    refined_probs = F.softmax(refined_logits, dim=1)
                    pre_value_max, pre_index_max = refined_probs.max(1)
                    
                    # 生成新的 One-Hot 伪标签
                    pseudo_targets = torch.zeros_like(current_targets)
                    pseudo_targets.scatter_(1, pre_index_max.unsqueeze(1), 1.0)
                    
                    # 只替换原训练集中高置信度节点的标签
                    relabel_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
                    relabel_mask[self.train_idx] = pre_value_max[self.train_idx] >= self.p_sel_onehot
                    current_targets[relabel_mask] = pseudo_targets[relabel_mask]
                    
                    # 将高置信度未标注节点加入训练，并使用伪标签监督
                    unlabeled_mask = torch.ones(self.num_nodes, dtype=torch.bool, device=self.device)
                    unlabeled_mask[self.train_idx] = False
                    pseudo_mask = unlabeled_mask & (pre_value_max >= self.p_sel)
                    current_targets[pseudo_mask] = pseudo_targets[pseudo_mask]
                    train_mask = train_all_pos_bool | pseudo_mask
                    current_train_idx = torch.nonzero(train_mask, as_tuple=False).view(-1)

                if not self.is_gra_noise:
                    better_inex = 0

                # 2. Graph Self-Improvement (图结构去噪更新)
                # 只有当验证集效果提升时，才更新图结构
                if is_best and better_inex:
                    with torch.no_grad():
                        x_dis_mid = x_dis.detach().clone()
                        # 融合特征相似度与多跳连通性
                        x_dis_mid = x_dis_mid * adj_label
                        
                        # 保留 Top-K 比例的高置信度边，其余置 0
                        val_, _ = torch.topk(x_dis_mid, int(x_dis_mid.size(0) * (1 - self.p_gra_sel)))
                        adj_label = torch.where(x_dis_mid > val_[:, -1].unsqueeze(1), x_dis_mid, torch.zeros_like(x_dis_mid))
                        
                    if debug and self.logger:
                        self.logger.info(f"[Epoch {epoch}] Graph topology updated.")

            if debug and epoch % 10 == 0 and self.logger:
                self.logger.info(f"Epoch {epoch:04d} | Loss: {loss_train.item():.4f} | Val Acc: {val_acc:.2f}%")

        # 训练结束，加载最优权重进行最终推理
        self.model.load_state_dict(best_model_wts)
        self.model.eval()
        with torch.no_grad():
            self.final_pred, _ = self.model(self.features)

        if self.logger:
            self.logger.info("RNCGLN Training Finished.")

    def evaluation(self, task_type='node_classification', backbone_type='gcn'):
        """
        OpenRTAG 标准评测接口。
        RNCGLN 本身就是一个完整的端到端分类模型，自带骨干网络，因此忽略传入的 backbone_type。
        """
        if self.final_pred is None:
            raise RuntimeError("Please call train() before evaluation().")
        
        # 使用记录的最优预测结果计算测试集准确率
        test_acc = accuracy(self.final_pred[self.test_idx], self.labels[self.test_idx])
        
        if self.logger:
            self.logger.info(f"RNCGLN Test Accuracy: {test_acc:.2f}%")
            
        return test_acc
