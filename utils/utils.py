import torch
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
import random
import os.path as osp
import numpy.ctypeslib as ctl
from ctypes import c_int

def scipy_sparse_to_sparse_tensor(sparse_mx):
    '''
    Convert a scipy sparse matrix to a torch sparse tensor.

    Parameters
    ----------
    sparse_mx : scipy.sparse_matrix
        Sparse matrix to convert.

    Returns
    -------
    sparse_tensor: torch.Tensor in sparse form
        A tensor stored in sparse form.
    '''
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def sparse_tensor_to_scipy_sparse(sparse_tensor):
    '''
    Convert a torch sparse tensor to a scipy sparse matrix.

    Parameters
    ----------
    sparse_tensor : torch.Tensor in sparse form
        A tensor stored in sparse form to convert.

    Returns
    -------
    sparse_mx : scipy.sparse_matrix
        Sparse matrix.

    '''
    sparse_tensor = sparse_tensor.cpu()
    row = sparse_tensor.coalesce().indices()[0].numpy()
    col = sparse_tensor.coalesce().indices()[1].numpy()
    values = sparse_tensor.coalesce().values().numpy()
    return sp.coo_matrix((values, (row, col)), shape=sparse_tensor.shape)
def scipy_sparse_mat_to_torch_sparse_tensor(sparse_mx):
    """
    将scipy的sparse matrix转换成torch的sparse tensor.
    """
    if not isinstance(sparse_mx, sp.coo_matrix):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def adj_to_symmetric_norm(adj, r=0.5):
    adj = adj + adj.transpose() + sp.eye(adj.shape[0])
    # adj = adj + sp.eye(adj.shape[0])
    adj = adj.tocoo()
    row, col = torch.tensor(adj.row, dtype=torch.long), torch.tensor(adj.col, dtype=torch.long)
    edge_weight = torch.ones(len(adj.data))
    adj = csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(adj.shape[0], adj.shape[0]))

    degrees = np.array(adj.sum(1))
    r_inv_sqrt_left = np.power(degrees, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)

    r_inv_sqrt_right = np.power(degrees, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)

    adj_normalized = adj.dot(r_mat_inv_sqrt_left).transpose().dot(r_mat_inv_sqrt_right)
    return adj_normalized

def adj_to_symmetric_norm_tensor(adj, r=0.5):
    # 确保输入的邻接矩阵是对称的并添加自环
    adj = torch.tril(adj) + torch.tril(adj.T, -1)
    adj = adj + torch.eye(adj.size(0), device=adj.device)

    # 计算度矩阵
    degrees = adj.sum(dim=1)
    
    # 左度矩阵的 (r-1) 次幂
    r_inv_sqrt_left = torch.pow(degrees, r - 1)
    r_inv_sqrt_left[torch.isinf(r_inv_sqrt_left)] = 0.0
    r_mat_inv_sqrt_left = torch.diag(r_inv_sqrt_left)

    # 右度矩阵的 -r 次幂
    r_inv_sqrt_right = torch.pow(degrees, -r)
    r_inv_sqrt_right[torch.isinf(r_inv_sqrt_right)] = 0.0
    r_mat_inv_sqrt_right = torch.diag(r_inv_sqrt_right)

    # 归一化邻接矩阵
    adj_normalized = torch.mm(torch.mm(r_mat_inv_sqrt_left, adj), r_mat_inv_sqrt_right)

    return adj_normalized

def edgeindex(adj):
    adj = adj + adj.transpose() + sp.eye(adj.shape[0])
    adj = adj.tocoo()
    row, col = torch.tensor(adj.row, dtype=torch.long), torch.tensor(adj.col, dtype=torch.long)
    edge_weight = torch.ones(len(adj.data))
    adj = csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(adj.shape[0], adj.shape[0]))
    return adj.nonzero()

def accuracy(output, labels, return_idx=False):
    pred = output.max(1)[1].type_as(labels)
    correct = pred.eq(labels).double()
    if not return_idx:
        return (correct.sum() / len(labels) * 100.0).item()
    else:
        return (correct.sum() / len(labels) * 100.0).item(), np.where(correct.cpu()==1)
    
def get_h_pair(node_id, num_nodes, h):
    h_pairs = []
    for i in range(num_nodes):
        h_pairs.append(torch.cat((h[node_id], h[i])))
    h_pairs = torch.stack(h_pairs)
    return h_pairs
    
def top_k_neighbours(num_nodes, edge_predictor, h, k, device):
    edge_index = []
    for i in range(num_nodes):
        h_pairs = get_h_pair(i, num_nodes, h).to(device)
        edge_predictor.eval()
        edge_prob = edge_predictor(h_pairs)
        edge_prob = edge_prob.squeeze()
        edge_prob[i] = 0
        _, indices = torch.topk(edge_prob, k=k)
        for j in indices:
            edge_index.append([i, j])
    edge_index = torch.tensor(edge_index)
    edge_index = torch.unique(edge_index, dim=0)
    return edge_index

def top_k_neighbours_with_thr(num_nodes, edge_predictor, h, k, device, thr=0.8):
    edge_index = []
    for i in range(num_nodes):
        h_pairs = get_h_pair(i, num_nodes, h).to(device)
        edge_predictor.eval()
        edge_prob = edge_predictor(h_pairs)
        edge_prob = edge_prob.squeeze()
        edge_prob[i] = 0
        _, indices = torch.topk(edge_prob, k=k)
        for j in indices:
            if edge_prob[j] > thr:
                edge_index.append([i, j])
    edge_index = torch.tensor(edge_index)
    edge_index = torch.unique(edge_index, dim=0)
    return edge_index

def top_k_neighbours_with_thr2(num_nodes, sim_A, k, thr=0.5):
    edge_index = []
    for i in range(num_nodes):
        edge_prob = sim_A[i]
        edge_prob[i] = -1
        _, indices = torch.topk(edge_prob, k=k)
        for j in indices:
            if edge_prob[j] > thr:
                edge_index.append([i, j])
    edge_index = torch.tensor(edge_index)
    edge_index = torch.unique(edge_index, dim=0)
    return edge_index
def node_cls_train(model, train_idx, labels, device, optimizer, loss_fn):
    model.train()
    optimizer.zero_grad()
    train_output = model.model_forward(train_idx, device)
    loss_train = loss_fn(train_output, labels[train_idx]) 
    acc_train = accuracy(train_output, labels[train_idx])
    loss_train.backward()
    optimizer.step()
    return loss_train.item(), acc_train

def node_cls_evaluate(model, val_idx, test_idx, labels, device):
    model.eval()
    val_output = model.model_forward(idx=val_idx, device=device)
    test_output = model.model_forward(idx=test_idx, device=device)
    acc_val = accuracy(val_output, labels[val_idx])
    acc_test = accuracy(test_output, labels[test_idx])
    return acc_val, acc_test

def eval_edge_pred(adj_pred, val_edges, edge_labels):
    logits = adj_pred[val_edges.T]
    logits = np.nan_to_num(logits)
    roc_auc = roc_auc_score(edge_labels, logits)
    ap_score = average_precision_score(edge_labels, logits)
    return roc_auc, ap_score

def cosine_sim(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def group_cos_sim(group_v):
    mean_v = np.mean(group_v, axis=0)
    cos_sim = [cosine_sim(mean_v, v) for v in group_v]
    mean_cos_sim = np.mean(cos_sim)
    return mean_cos_sim

def get_rankings(lst):
    sorted_indices = np.argsort(lst)  
    rankings = np.empty_like(sorted_indices)  
    for rank, index in enumerate(sorted_indices):
        rankings[index] = rank + 1
    return rankings

def get_central_node(group, x, class_num, seed, G, alpha, k):
    # calculate kmeans ranking score
    kmeans = KMeans(n_clusters=class_num, random_state=seed)
    kmeans.fit(x[group])
    cluster_centers = kmeans.cluster_centers_
    group_labels = kmeans.labels_
    kmeans_scores = []
    for i, node in enumerate(group):
        group_id = group_labels[i]
        kmeans_scores.append(1 / (1 + np.linalg.norm(x[node] - cluster_centers[group_id])))
    kmeans_rankings = get_rankings(kmeans_scores)

    # calculate pagerank ranking score
    # G = nx.from_numpy_matrix(adj_matrix, create_using=nx.Graph)
    subgraph = G.subgraph(group)
    pagerank_scores = nx.pagerank(subgraph)
    pagerank_scores = [pagerank_scores[node] for node in group]
    pagerank_rankings = get_rankings(pagerank_scores)

    final_scores = []
    for x, y in zip(kmeans_rankings, pagerank_rankings):
        final_scores.append(x + alpha*y)
    
    topk_indices = np.argsort(final_scores)[-k:][::-1]
    # print(final_scores)
    # print(topk_indices)
    return [group[i] for i in topk_indices]

def normalize_tensor(adj, add_loop=True):
    adj_loop = adj + torch.eye(adj.shape[0]) if add_loop else adj
    rowsum = adj_loop.sum(1)
    r_inv = rowsum.pow(-1/2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag(r_inv)
    A = r_mat_inv @ adj_loop
    A = A @ r_mat_inv
    return A
def sym_adj(adj):
    sym_adj = adj
    sym_adj = np.maximum(sym_adj, sym_adj.T)
    np.fill_diagonal(sym_adj, 1)
    return sym_adj
def sample_undir_val_edge(adj, edge_frac):
    n_edges_sample = int(edge_frac * adj.nnz)
    # sample negative edges
    neg_edges = []
    added_edges = set()
    while len(neg_edges) < n_edges_sample:
        i = np.random.randint(0, adj.shape[0])
        j = np.random.randint(0, adj.shape[0])
        if i == j:
            continue
        if adj[i, j] > 0:
            continue
        if (i, j) in added_edges:
            continue
        neg_edges.append([i, j])
        added_edges.add((i, j))
        added_edges.add((j, i))
    neg_edges = np.asarray(neg_edges)
    # sample positive edges
    nz_upper = np.array(sp.triu(adj, k=1).nonzero()).T
    np.random.shuffle(nz_upper)
    pos_edges = nz_upper[:n_edges_sample]
    val_edges_idx = np.concatenate((pos_edges, neg_edges), axis=0)
    val_edge_labels = np.array([1]*n_edges_sample + [0]*n_edges_sample)
    return val_edges_idx, val_edge_labels

def feature_smoothing(adj, X):
    adj = (adj.t() + adj)/2
    rowsum = adj.sum(1)
    r_inv = rowsum.flatten()
    D = torch.diag(r_inv)
    L = D - adj

    r_inv = r_inv  + 1e-3
    r_inv = r_inv.pow(-1/2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = (torch.diag(r_inv))
    # L = r_mat_inv @ L
    L = (r_mat_inv @ L @ r_mat_inv)

    XLXT = torch.matmul(torch.matmul(X.t(), L), X)
    loss_smooth_feat = torch.trace(XLXT)
    return loss_smooth_feat

def random_walk(adj_matrix, start_node, num_steps=3):
    current_node = start_node
    path = [current_node]  # 用于存储游走路径
    
    for _ in range(num_steps):
        # 获取当前节点的邻居
        neighbors = np.where(adj_matrix[current_node] == 1)[1]
        
        if len(neighbors) == 0:
            break  # 如果没有邻居，结束游走
        
        # 随机选择一个邻居作为下一步节点
        current_node = random.choice(neighbors)
        path.append(current_node)  # 记录下一步的节点
    
    return path

def squeeze_first_dimension(feat_list):
    if isinstance(feat_list, torch.Tensor):
        if len(feat_list.shape) == 3:
            feat_list = feat_list[0]
    elif isinstance(feat_list, list):
        if len(feat_list[0].shape) == 3:
            for i in range(len(feat_list)):
                feat_list[i] = feat_list[i].squeeze(dim=0)
    return feat_list

def csr_sparse_dense_matmul(adj, feature):
    file_path = osp.abspath(__file__)
    dir_path = osp.split(file_path)[0]

    ctl_lib = ctl.load_library(osp.join(dir_path, "csrc", "libmatmul.so"), dir_path)

    arr_1d_int = ctl.ndpointer(
        dtype=np.int32,
        ndim=1,
        flags="CONTIGUOUS"
    )

    arr_1d_float = ctl.ndpointer(
        dtype=np.float32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    ctl_lib.FloatCSRMulDenseOMP.argtypes = [arr_1d_float, arr_1d_float, arr_1d_int, arr_1d_int, arr_1d_float,
                                            c_int, c_int]
    ctl_lib.FloatCSRMulDenseOMP.restypes = None

    answer = np.zeros(feature.shape).astype(np.float32).flatten()
    data = adj.data.astype(np.float32)
    indices = adj.indices
    indptr = adj.indptr
    mat = feature.flatten()
    mat_row, mat_col = feature.shape

    ctl_lib.FloatCSRMulDenseOMP(answer, data, indices, indptr, mat, mat_row, mat_col)

    return answer.reshape(feature.shape)

class EdgeStructure:
    def __init__(self, row, col):
        self.row = row
        self.col = col

def dropedge_jaccard(A, iA, jA, features, threshold):
    """ 基于 Jaccard 相似度剪枝 (原地修改 A.data) """
    removed_cnt = 0
    # 注意：此处假设 A, iA, jA 来自 triu 矩阵（只处理上三角，避免重复计算）
    for row in range(len(iA)-1):
        for i in range(iA[row], iA[row+1]):
            n1 = row
            n2 = jA[i]
            a, b = features[n1], features[n2]
            intersection = np.count_nonzero(a*b)
            union = np.count_nonzero(a) + np.count_nonzero(b) - intersection
            
            if union > 0:
                J = intersection * 1.0 / union
            else:
                J = 0
                
            if J < threshold:
                A[i] = 0
                removed_cnt += 1
    return removed_cnt

def dropedge_cosine(A, iA, jA, features, threshold):
    """ 基于 Cosine 相似度剪枝 (原地修改 A.data) """
    removed_cnt = 0
    for row in range(len(iA)-1):
        for i in range(iA[row], iA[row+1]):
            n1 = row
            n2 = jA[i]
            a, b = features[n1], features[n2]
            inner_product = (a * b).sum()
            norm_a = np.sqrt(np.square(a).sum())
            norm_b = np.sqrt(np.square(b).sum())
            
            C = inner_product / (norm_a * norm_b + 1e-8)
            if C <= threshold:
                A[i] = 0
                removed_cnt += 1
    return removed_cnt

def aug_random_edge(input_adj, adj_delete, recover_percent=0.2):
    """ 
    随机恢复部分被删除的边，用于生成对比学习的增强视图 (Augmentation View)。
    """
    percent = recover_percent
    adj_delete = sp.tril(adj_delete) # 只取下三角，避免重复
    row_idx, col_idx = adj_delete.nonzero()
    edge_num = int(len(row_idx))
    add_edge_num = int(edge_num * percent)
    
    aug_adj = input_adj.copy().tolil() # 使用 LIL 格式以便高效修改结构

    edge_list = [(i, j) for i, j in zip(row_idx, col_idx)]
    if edge_num > 0:
        edge_idx = [i for i in range(edge_num)]
        add_idx = random.sample(edge_idx, min(add_edge_num, edge_num))

        for i in add_idx:
            u, v = edge_list[i]
            aug_adj[u, v] = 1
            aug_adj[v, u] = 1

    return aug_adj.tocsr()

def get_feat_mask(features, mask_rate):
    feat_node = features.shape[1]
    mask = torch.zeros(features.shape, device=features.device)
    samples = np.random.choice(feat_node, size=int(feat_node * mask_rate), replace=False)
    mask[:, samples] = 1
    return mask

def split_batch(init_list, batch_size):
    groups = zip(*(iter(init_list),) * batch_size)
    end_list = [list(i) for i in groups]
    count = len(init_list) % batch_size
    end_list.append(init_list[-count:]) if count != 0 else end_list
    return end_list

def normalize_dense(adj, add_loop=False):
    """
    对稠密张量进行对称归一化: D^-0.5 * A * D^-0.5
    输入: adj (N, N) Dense Tensor
    输出: norm_adj (N, N) Dense Tensor
    """
    if add_loop:
        adj = adj + torch.eye(adj.shape[0], device=adj.device)
    
    # 计算度矩阵 D
    degree = adj.sum(dim=1)
    
    # 计算 D^-0.5
    d_inv_sqrt = torch.pow(degree, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0. # 处理孤立节点 (degree=0)
    
    # 构建对角矩阵
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    
    # 矩阵乘法: D^-0.5 * A * D^-0.5
    return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)

def symmetry(adj):
    """
    强制矩阵对称化: (A + A.T) / 2
    输入: adj (N, N) Dense Tensor
    """
    return (adj + adj.t()) / 2

def knn_graph(adj, k):
    """
    保留 Dense 矩阵中每行的 Top-K 值 (Sparsification)。
    输入 adj: (N, N) Tensor
    输出 adj: (N, N) Tensor, 仅保留 TopK, 其余为 0
    """
    # 如果 k 大于节点数，直接返回原图
    if k >= adj.shape[1]:
        return adj
    
    # 获取 topk 的值和索引
    # dim=1 表示对每一行取 topk
    topk_values, topk_indices = torch.topk(adj, k=k, dim=1)
    
    # 创建全 0 的 Mask
    mask = torch.zeros_like(adj)
    
    # scatter_(dim, index, src)
    # 在 indices 指定的位置填入 1
    mask.scatter_(1, topk_indices, 1.0)
    
    # 只保留 Mask 为 1 的位置的值
    return adj * mask
