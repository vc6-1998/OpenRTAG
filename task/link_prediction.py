import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from utils.utils import adj_to_symmetric_norm, scipy_sparse_to_sparse_tensor


def _unique_undirected_edges(data):
    row = data.edge.row.cpu().numpy() if torch.is_tensor(data.edge.row) else np.asarray(data.edge.row)
    col = data.edge.col.cpu().numpy() if torch.is_tensor(data.edge.col) else np.asarray(data.edge.col)
    edges = np.stack([row, col], axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.sort(edges, axis=1)
    return np.unique(edges, axis=0)


def _split_edges(unique_edges, val_ratio=0.1, test_ratio=0.1):
    perm = np.random.permutation(len(unique_edges))
    unique_edges = unique_edges[perm]
    num_val = max(1, int(len(unique_edges) * val_ratio))
    num_test = max(1, int(len(unique_edges) * test_ratio))
    num_train = max(1, len(unique_edges) - num_val - num_test)

    train_edges = unique_edges[:num_train]
    val_edges = unique_edges[num_train:num_train + num_val]
    test_edges = unique_edges[num_train + num_val:]
    return train_edges, val_edges, test_edges


def _sample_negative_edges(num_nodes, pos_edges, num_samples):
    existing = {tuple(edge) for edge in pos_edges.tolist()}
    neg_edges = []
    used = set()

    while len(neg_edges) < num_samples:
        remaining = num_samples - len(neg_edges)
        src = np.random.randint(0, num_nodes, size=remaining * 2)
        dst = np.random.randint(0, num_nodes, size=remaining * 2)
        for u, v in zip(src, dst):
            if u == v:
                continue
            edge = (u, v) if u < v else (v, u)
            if edge in existing or edge in used:
                continue
            used.add(edge)
            neg_edges.append(edge)
            if len(neg_edges) >= num_samples:
                break

    return np.asarray(neg_edges, dtype=np.int64)


def _build_train_graph(train_edges, num_nodes):
    undirected = np.vstack([train_edges, train_edges[:, ::-1]])
    row = torch.tensor(undirected[:, 0], dtype=torch.long)
    col = torch.tensor(undirected[:, 1], dtype=torch.long)
    values = np.ones(len(row), dtype=np.float32)

    from scipy.sparse import csr_matrix

    return csr_matrix((values, (row.numpy(), col.numpy())), shape=(num_nodes, num_nodes)), row, col


def _build_model(gnn_type, data, device, hidden_dim, dropout, num_heads, train_adj, row, col):
    gnn_type = gnn_type.lower()
    if gnn_type == "gcn":
        from backbone.gcn import GCN

        adj_matrix = adj_to_symmetric_norm(train_adj)
        adj_matrix = scipy_sparse_to_sparse_tensor(adj_matrix).to(device)
        model = GCN(data.x.shape[1], hidden_dim, hidden_dim, dropout).to(device)
    elif gnn_type == "gat":
        from backbone.gat import GAT

        edge_index = torch.stack([row, col], dim=0).to(device)
        model = GAT(data.x.shape[1], hidden_dim, hidden_dim, num_heads, dropout, task_level="edge").to(device)
        adj_matrix = edge_index
    elif gnn_type == "graphsage":
        from backbone.graphsage import GraphSAGE

        edge_index = torch.stack([row, col], dim=0).to(device)
        model = GraphSAGE(data.x.shape[1], hidden_dim, hidden_dim, dropout, task_level="edge").to(device)
        adj_matrix = edge_index
    else:
        raise NotImplementedError(f"Unsupported gnn_type for link prediction: {gnn_type}")

    return model, adj_matrix


def _edge_scores(embeddings, edges):
    src = torch.tensor(edges[:, 0], dtype=torch.long, device=embeddings.device)
    dst = torch.tensor(edges[:, 1], dtype=torch.long, device=embeddings.device)
    return (embeddings[src] * embeddings[dst]).sum(dim=-1)


def _evaluate_auc_ap(embeddings, pos_edges, neg_edges):
    with torch.no_grad():
        pos_scores = torch.sigmoid(_edge_scores(embeddings, pos_edges)).detach().cpu().numpy()
        neg_scores = torch.sigmoid(_edge_scores(embeddings, neg_edges)).detach().cpu().numpy()
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    return roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score)


def link_prediction_task(
    data,
    logger,
    device,
    hidden_dim,
    gnn_type,
    num_heads=8,
    lr=0.01,
    weight_decay=5e-4,
    epochs=200,
    dropout=0.5,
    debug=False,
):
    unique_edges = _unique_undirected_edges(data)
    train_edges, val_edges, test_edges = _split_edges(unique_edges)

    train_neg_edges = _sample_negative_edges(data.num_node, unique_edges, len(train_edges))
    val_neg_edges = _sample_negative_edges(data.num_node, unique_edges, len(val_edges))
    test_neg_edges = _sample_negative_edges(data.num_node, unique_edges, len(test_edges))

    train_adj, row, col = _build_train_graph(train_edges, data.num_node)
    model, adj_matrix = _build_model(
        gnn_type,
        data,
        device,
        hidden_dim,
        dropout,
        num_heads,
        train_adj,
        row,
        col,
    )

    features = data.x.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = -1.0
    best_test = -1.0
    best_val_ap = -1.0
    best_test_ap = -1.0

    train_edge_labels = torch.cat(
        [
            torch.ones(len(train_edges), device=device),
            torch.zeros(len(train_neg_edges), device=device),
        ]
    )

    for epoch in range(epochs):
        model.train()
        embeddings = model(features, adj_matrix)
        pos_logits = _edge_scores(embeddings, train_edges)
        neg_logits = _edge_scores(embeddings, train_neg_edges)
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss = loss_fn(logits, train_edge_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            embeddings = model(features, adj_matrix)
            train_auc, train_ap = _evaluate_auc_ap(embeddings, train_edges, train_neg_edges)
            val_auc, val_ap = _evaluate_auc_ap(embeddings, val_edges, val_neg_edges)
            test_auc, test_ap = _evaluate_auc_ap(embeddings, test_edges, test_neg_edges)

        if val_auc > best_val:
            best_val = val_auc
            best_test = test_auc
            best_val_ap = val_ap
            best_test_ap = test_ap

        if debug:
            logger.info(
                f"[Epoch {epoch + 1}] Loss: {loss.item():.4f} | "
                f"Train AUC/AP: {train_auc:.4f}/{train_ap:.4f} | "
                f"Val AUC/AP: {val_auc:.4f}/{val_ap:.4f} | "
                f"Test AUC/AP: {test_auc:.4f}/{test_ap:.4f}"
            )

    logger.info(
        f"Best Val AUC/AP: {best_val:.4f}/{best_val_ap:.4f} | "
        f"Best Test AUC/AP: {best_test:.4f}/{best_test_ap:.4f}"
    )
    return {
        "primary_metric": "auc",
        "best_val": float(best_val),
        "best_test": float(best_test),
        "best_val_ap": float(best_val_ap),
        "best_test_ap": float(best_test_ap),
    }
