import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from dataprocess.scenarios import data_type_has_component
from utils.utils import adj_to_symmetric_norm, scipy_sparse_to_sparse_tensor


def _build_graph_inputs(data, device, gnn_type, hidden_dim, num_heads, dropout):
    gnn_type = gnn_type.lower()
    if gnn_type == "gcn":
        from backbone.gcn import GCN

        adj_matrix = adj_to_symmetric_norm(data.adj)
        adj_matrix = scipy_sparse_to_sparse_tensor(adj_matrix).to(device)
        model = GCN(data.x.shape[1], hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == "gat":
        from backbone.gat import GAT

        edge_index = torch.stack([data.edge.row, data.edge.col], dim=1)
        edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
        edge_index = torch.unique(edge_index, dim=0).t()
        adj_matrix = edge_index.to(device)
        model = GAT(data.x.shape[1], hidden_dim, data.num_classes, num_heads, dropout).to(device)
    elif gnn_type == "graphsage":
        from backbone.graphsage import GraphSAGE

        edge_index = torch.stack([data.edge.row, data.edge.col], dim=1)
        edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
        edge_index = torch.unique(edge_index, dim=0).t()
        adj_matrix = edge_index.to(device)
        model = GraphSAGE(
            data.x.shape[1],
            hidden_dim,
            data.num_classes,
            dropout,
            task_level="edge",
        ).to(device)
    else:
        raise NotImplementedError(f"Unsupported gnn_type for clustering: {gnn_type}")

    return model, adj_matrix


def _build_eval_indices(data, labels, imbtype):
    if data_type_has_component(imbtype, "label_imbalance"):
        classes, counts = torch.unique(labels, return_counts=True)
        class_count_dict = {int(cls): int(cnt) for cls, cnt in zip(classes, counts)}
        avg_count = sum(class_count_dict.values()) / len(class_count_dict)
        minority_classes = [cls for cls, cnt in class_count_dict.items() if cnt < avg_count]

        val_idx = [idx for idx in data.val_idx if labels[idx].item() in minority_classes]
        test_idx = [idx for idx in data.test_idx if labels[idx].item() in minority_classes]
        return np.array(data.train_idx), np.array(val_idx), np.array(test_idx)

    return np.array(data.train_idx), np.array(data.val_idx), np.array(data.test_idx)


def node_clustering_task(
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
    max_iter=300,
    kmeans_seed=2025,
    average_method="arithmetic",
    imbtype="normal",
    debug=False,
):
    model, adj_matrix = _build_graph_inputs(data, device, gnn_type, hidden_dim, num_heads, dropout)

    features = data.x.to(device)
    labels = data.y.to(device)
    labels_npy = data.y.cpu().numpy()

    train_idx, val_idx, test_idx = _build_eval_indices(data, labels, imbtype)
    train_mask = torch.tensor(train_idx, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    best_test = -1.0

    for epoch in range(epochs):
        model.train()
        logits = model(features, adj_matrix)
        loss = loss_fn(logits[train_mask], labels[train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits, embeddings = model(features, adj_matrix, return_embedding=True)
            embeddings = embeddings.detach().cpu().numpy()
            km = KMeans(
                n_clusters=data.num_classes,
                init="k-means++",
                n_init=10,
                max_iter=max_iter,
                random_state=kmeans_seed,
            )
            pred = km.fit_predict(embeddings)

            nmi_train = normalized_mutual_info_score(
                labels_npy[train_idx], pred[train_idx], average_method=average_method
            )
            nmi_val = normalized_mutual_info_score(
                labels_npy[val_idx], pred[val_idx], average_method=average_method
            )
            nmi_test = normalized_mutual_info_score(
                labels_npy[test_idx], pred[test_idx], average_method=average_method
            )

        if nmi_val > best_val:
            best_val = nmi_val
            best_test = nmi_test

        if debug:
            logger.info(
                f"[Epoch {epoch + 1}] Loss: {loss.item():.4f} | "
                f"Train NMI: {nmi_train:.4f} | Val NMI: {nmi_val:.4f} | Test NMI: {nmi_test:.4f}"
            )

    logger.info(f"Best Val: {best_val:.4f} | Best Test: {best_test:.4f}")
    return {
        "primary_metric": "nmi",
        "best_val": float(best_val),
        "best_test": float(best_test),
    }
