import torch
import torch.nn.functional as F

def add_knn(k, node_embed, edge_index, device):
    """
    使用 PyTorch 原生实现 kNN 建图并合并原有边，替代 DGL 版本
    """
    num_nodes = node_embed.shape[0]
    
    # 1. 计算 Cosine 相似度
    # 归一化特征
    x_norm = F.normalize(node_embed, dim=1, p=2)
    # 矩阵乘法计算相似度
    sim = torch.mm(x_norm, x_norm.t())
    
    # 排除自环 (将对角线设为极小值)
    sim.fill_diagonal_(-float('inf'))
    
    # 2. 获取 Top-K
    # indices: [N, k]
    _, indices = torch.topk(sim, k=k, dim=1)
    
    # 3. 构建 kNN 的 Edge Index [2, E_knn]
    # source: [0, 0, ..., 1, 1, ...]
    source = torch.arange(num_nodes, device=device).repeat_interleave(k)
    # target: [n0_1, n0_2, ..., n1_1, n1_2, ...]
    target = indices.flatten()
    
    knn_edge_index = torch.stack([source, target], dim=0)
    
    # 4. 转为无向图 (Add Reverse Edges)
    # 拼接 (u,v) 和 (v,u)
    knn_edge_index_rev = torch.stack([knn_edge_index[1], knn_edge_index[0]], dim=0)
    knn_edge_index = torch.cat([knn_edge_index, knn_edge_index_rev], dim=1)
    
    # 5. 合并原有边
    # 确保 edge_index 在同一设备上
    edge_index = edge_index.to(device)
    combined_edge_index = torch.cat([edge_index, knn_edge_index], dim=1)
    
    # 6. 去重 (Unique)
    # PyTorch 的 unique dim=1 可以去除重复的列（边）
    final_edge_index = torch.unique(combined_edge_index, dim=1)
    
    return final_edge_index


def calc_e1(adj: torch.Tensor):
    """
    计算一维结构熵
    """
    # 移除对角线元素 (自环)
    adj = adj - torch.diag_embed(torch.diag(adj))
    
    # 计算度
    degree = adj.sum(dim=1)
    vol = adj.sum()
    
    # 只计算度 > 0 的节点，避免 log(0)
    idx = degree.nonzero().reshape(-1)
    g = degree[idx]
    
    if vol == 0:
        return torch.tensor(0.0, device=adj.device)
        
    return -((g / vol) * torch.log2(g / vol)).sum()


def get_adj_matrix(node_num, edge_index, weight) -> torch.Tensor:
    """
    从 edge_index 和 weight 构建稠密邻接矩阵
    """
    adj_matrix = torch.zeros((node_num, node_num), device=edge_index.device)
    
    # 填充权重
    # 注意：这里假设 edge_index 和 weight 是对应的
    adj_matrix[edge_index[0], edge_index[1]] = weight
    
    # 去除对角线
    adj_matrix = adj_matrix - torch.diag_embed(torch.diag(adj_matrix))
    return adj_matrix


def get_weight(node_embedding, edge_index):
    """
    计算边权重 (基于 Pearson Correlation / Cosine)
    """
    node_num = node_embedding.shape[0]
    
    # 获取边的源节点和目标节点特征
    # edge_index: [2, E]
    src_emb = node_embedding[edge_index[0]]
    dst_emb = node_embedding[edge_index[1]]
    
    # 计算 Cosine Similarity (作为 Correlation 的近似或替代)
    # 原代码用的是 torch.corrcoef，但在大量边上循环会极慢。
    # 这里我们用 Cosine 批量计算，效果类似且极快。
    
    src_norm = F.normalize(src_emb, dim=1, p=2)
    dst_norm = F.normalize(dst_emb, dim=1, p=2)
    
    # Element-wise dot product
    weight = (src_norm * dst_norm).sum(dim=1)
    
    # 调整权重范围 (原代码逻辑: +1 后归一化)
    weight = weight + 1
    weight[torch.isnan(weight)] = 0
    
    M = weight.mean() / (2 * node_num)
    weight = weight + M
    
    return weight


def knn_maxE1(edge_index: torch.Tensor, node_embedding: torch.Tensor, device):
    """
    基于结构熵最大化选择最佳 k 值
    """
    old_e1 = 0
    node_num = node_embedding.shape[0]
    k = 1
    
    # 贪心搜索最佳 k
    while k < 50:
        # 构建当前 k 的图
        edge_index_k = add_knn(k, node_embedding, edge_index, device)
        
        # 计算权重
        weight = get_weight(node_embedding, edge_index_k)
        
        # 构建邻接矩阵并计算熵
        adj = get_adj_matrix(node_num, edge_index_k, weight)
        e1 = calc_e1(adj)
        
        # 判断增益
        if e1 - old_e1 > 0.1:
            k += 5
        elif e1 - old_e1 > 0.01:
            k += 3
        elif e1 - old_e1 > 0.001:
            k += 1
        else:
            break
        
        old_e1 = e1
        
    return k