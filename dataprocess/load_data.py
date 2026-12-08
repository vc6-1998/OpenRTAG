import os

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix

from dataprocess.feature_paths import (
    get_processed_text_source_path,
    resolve_processed_feature_path,
)
from dataprocess.scenarios import (
    VALID_MODALITIES,
    is_composite_data_type,
    parse_composite_data_type,
    parse_data_type,
    parse_single_data_type,
)
from dataprocess.undir import UnDirDataset
from dataprocess.utils import load_edge_index, load_feature_matrix
from utils.artifacts import resolve_artifact_path
from utils.path import resolve_data_root


def data_split(num_nodes, train_ratio, val_ratio, test_ratio):
    indices = np.arange(num_nodes)
    np.random.shuffle(indices)
    train_split_index = int(train_ratio * num_nodes)
    val_split_index = int((train_ratio + val_ratio) * num_nodes)
    test_split_index = int((train_ratio + val_ratio + test_ratio) * num_nodes)
    train_idx = indices[:train_split_index]
    val_idx = indices[train_split_index:val_split_index]
    test_idx = indices[val_split_index:test_split_index]
    return train_idx, val_idx, test_idx


def _ensure_numpy_index_array(indices):
    if indices is None:
        return None
    if isinstance(indices, np.ndarray):
        return indices.astype(np.int64, copy=False)
    if torch.is_tensor(indices):
        return indices.detach().cpu().numpy().astype(np.int64, copy=False)
    return np.asarray(indices, dtype=np.int64)


def _normalize_dataset_split_indices(dataset):
    for attr in ("train_idx", "val_idx", "test_idx"):
        if not hasattr(dataset, attr):
            continue
        setattr(dataset, attr, _ensure_numpy_index_array(getattr(dataset, attr)))


def _overwrite_dataset_features(dataset,
                                data_root,
                                data_name,
                                data_type,
                                node_ratio,
                                edge_ratio,
                                modify_ratio,
                                logger=None):
    feature_path = resolve_processed_feature_path(
        data_root=data_root,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"Missing processed feature file: {feature_path}. "
            "Please run `python build_embeddings.py` first."
        )

    x_np = load_feature_matrix(feature_path, dataset.num_node)
    dataset.x = torch.tensor(x_np, dtype=torch.float)
    dataset.num_features = dataset.x.shape[1]

    if logger:
        logger.info(f"Feature file path: {feature_path}")
        logger.info(f"Loaded scenario feature matrix from {feature_path}")


def _reshape_optional_feature_for_dataset(dataset, feature_np):
    if feature_np.shape[0] == int(dataset.num_node):
        return feature_np

    keep_nodes = getattr(dataset, "keep_nodes", None)
    if keep_nodes is not None:
        if torch.is_tensor(keep_nodes):
            keep_nodes = keep_nodes.detach().cpu().numpy()
        else:
            keep_nodes = np.asarray(keep_nodes, dtype=np.int64)

        max_index = int(np.max(keep_nodes)) if keep_nodes.size > 0 else -1
        if max_index >= 0 and feature_np.shape[0] > max_index:
            sliced = feature_np[keep_nodes]
            if sliced.shape[0] == int(dataset.num_node):
                return sliced

    raise ValueError(
        f"Optional feature row mismatch: got {feature_np.shape[0]}, "
        f"expected {dataset.num_node}."
    )


def _attach_optional_artifact_features(dataset,
                                       data_root,
                                       data_name,
                                       data_type,
                                       node_ratio,
                                       edge_ratio,
                                       modify_ratio,
                                       fallback_data_types=None,
                                       logger=None):
    artifact_specs = {
        "llm_x": "llm_x.npy",
        "ofa_x": "ofa_x.npy",
        "graphtext_x": "graphtext_x.npy",
        "graphgpt_x": "graphgpt_x.npy",
        "zerog_x": "zerog_x.npy",
        "engine_x": "engine_x.npy",
        "giant_x": "giant_x.npy",
        "graphadapter_x_prompt": "graphadapter_x_prompt.npy",
        "tape_x_orig": "tape_x_orig.npy",
        "tape_x_expl": "tape_x_expl.npy",
        "tape_x_pred": "tape_x_pred.npy",
    }
    if not hasattr(dataset, "_optional_feature_paths"):
        dataset._optional_feature_paths = {}

    artifact_data_types = [data_type]
    for fallback_data_type in fallback_data_types or []:
        if fallback_data_type not in artifact_data_types:
            artifact_data_types.append(fallback_data_type)

    for attr_name, filename in artifact_specs.items():
        candidate_paths = [
            resolve_artifact_path(
                data_root=data_root,
                data_name=data_name,
                filename=filename,
                data_type=artifact_data_type,
                node_ratio=node_ratio,
                edge_ratio=edge_ratio,
                modify_ratio=modify_ratio,
            )
            for artifact_data_type in artifact_data_types
        ]
        feature_path = next(
            (path for path in candidate_paths if os.path.exists(path)),
            candidate_paths[-1],
        )
        dataset._optional_feature_paths[attr_name] = feature_path
        if not os.path.exists(feature_path):
            continue

        feature_np = np.load(feature_path)
        feature_np = _reshape_optional_feature_for_dataset(dataset, feature_np)
        setattr(dataset, attr_name, torch.tensor(feature_np, dtype=torch.float))

        if logger:
            selected_data_type = artifact_data_types[candidate_paths.index(feature_path)]
            if selected_data_type != data_type:
                logger.info(
                    f"Optional artifact `{attr_name}` fallback: "
                    f"{data_type} -> {selected_data_type}"
                )
            logger.info(f"Loaded optional feature `{attr_name}` from {feature_path}")


def _apply_text_component(dataset,
                          data_root,
                          data_name,
                          component,
                          node_ratio,
                          modify_ratio,
                          logger=None):
    path = get_processed_text_source_path(
        data_root=data_root,
        data_name=data_name,
        data_type=component,
        node_ratio=node_ratio,
        modify_ratio=modify_ratio,
    )
    texts = np.load(path, allow_pickle=True)
    if texts.ndim == 0 or texts.shape[0] != dataset.num_node:
        raise ValueError(f"{path}: expected one text entry for each of {dataset.num_node} nodes")
    dataset.texts = texts
    if logger:
        logger.info(f"Applied component {component}: loaded text data from {path}")


def _apply_structure_component(dataset,
                               data_root,
                               data_name,
                               component,
                               edge_ratio,
                               logger=None):
    modal, degradation = parse_single_data_type(component)
    path = os.path.join(
        data_root,
        data_name,
        "processed",
        degradation,
        modal,
        f"edge_index_{edge_ratio}.npy",
    )
    edge_index = torch.tensor(load_edge_index(path, dataset.num_node)).t()
    edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
    edge_index = torch.unique(edge_index, dim=0).t()
    row, col = edge_index
    data = np.ones(edge_index.shape[1])
    adj_new = csr_matrix(
        (data, (row.numpy(), col.numpy())),
        shape=(dataset.num_node, dataset.num_node),
    )
    dataset.edge.row, dataset.edge.col = row, col
    dataset.adj = adj_new
    dataset.graph = nx.from_scipy_sparse_array(adj_new)
    if logger:
        logger.info(f"Applied component {component}: loaded edge data from {path}")


def _apply_label_imbalance(dataset, path):
    node_mask = np.load(path)
    dataset.num_node = np.count_nonzero(node_mask)
    node_mask = torch.tensor(node_mask, dtype=torch.long)

    edge_index = torch.stack([dataset.edge.row, dataset.edge.col], dim=1)
    edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
    edge_index = torch.unique(edge_index, dim=0).t()
    src, dst = edge_index
    edge_keep_mask = (node_mask[src] == 1) & (node_mask[dst] == 1)
    new_edge_index = edge_index[:, edge_keep_mask]

    keep_nodes = torch.nonzero(node_mask, as_tuple=True)[0]
    dataset.keep_nodes = keep_nodes
    node_mapping = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(keep_nodes)}
    new_edge_index[0] = torch.tensor(
        [node_mapping[node.item()] for node in new_edge_index[0]]
    )
    new_edge_index[1] = torch.tensor(
        [node_mapping[node.item()] for node in new_edge_index[1]]
    )

    new_edge_index = new_edge_index.t()
    new_edge_index = torch.concat(
        (new_edge_index, torch.flip(new_edge_index, dims=[1])),
        dim=0,
    )
    new_edge_index = torch.unique(new_edge_index, dim=0).t()
    row, col = new_edge_index
    edge_weight = np.ones(new_edge_index.shape[1])
    adj_new = csr_matrix(
        (edge_weight, (row.numpy(), col.numpy())),
        shape=(dataset.num_node, dataset.num_node),
    )
    dataset.edge.row = row
    dataset.edge.col = col
    dataset.num_edge = new_edge_index.shape[1]
    dataset.adj = adj_new
    dataset.graph = nx.from_scipy_sparse_array(adj_new)

    dataset.texts = [
        dataset.texts[index]
        for index, mask in enumerate(node_mask)
        if mask == 1
    ]
    dataset.y = dataset.y[keep_nodes].to(torch.long)
    dataset.x = dataset.x[keep_nodes]
    dataset.train_idx, dataset.val_idx, dataset.test_idx = data_split(
        dataset.num_node,
        0.6,
        0.2,
        0.2,
    )


def _apply_label_component(dataset,
                           data_root,
                           data_name,
                           component,
                           node_ratio,
                           logger=None):
    modal, degradation = parse_single_data_type(component)
    filename = (
        f"label_mask_{node_ratio}.npy"
        if degradation == "imbalance"
        else f"y_{node_ratio}.npy"
    )
    path = os.path.join(
        data_root,
        data_name,
        "processed",
        degradation,
        modal,
        filename,
    )

    if degradation == "imbalance":
        _apply_label_imbalance(dataset, path)
    elif degradation == "sparsity":
        sparse_labels = torch.tensor(np.load(path), dtype=torch.long)
        labels = dataset.y.clone()
        labels[dataset.train_idx] = sparse_labels[dataset.train_idx]
        dataset.y = labels.to(torch.long)
        dataset.train_idx = dataset.train_idx[dataset.y[dataset.train_idx] != -1]
    elif degradation == "noise":
        noise_labels = torch.tensor(np.load(path), dtype=torch.long)
        labels = dataset.y.clone()
        labels[dataset.train_idx] = noise_labels[dataset.train_idx]
        dataset.y = labels.to(torch.long)

    if logger:
        logger.info(f"Applied component {component}: loaded label data from {path}")


def _ordered_components(components):
    components_by_modality = {
        parse_single_data_type(component)[0]: component
        for component in components
    }
    return [
        components_by_modality[modality]
        for modality in VALID_MODALITIES
        if modality in components_by_modality
    ]


def load_data(logger=None,
              data_root=None,
              data_name=None,
              data_type=None,
              node_ratio=0.2,
              edge_ratio=0.4,
              modify_ratio=0.8,
              need_graph=True):
    data_root = str(resolve_data_root(data_root))
    components = parse_data_type(data_type)
    ordered_components = _ordered_components(components)
    components_by_modality = {
        parse_single_data_type(component)[0]: component
        for component in ordered_components
    }

    # Load Datasets
    if logger:
        logger.info(f"Loading dataset: {data_name}...")
    if data_name in [
        "cora",
        "citeseer",
        "pubmed",
        "instagram",
        "reddit",
        "wikics",
        "arxiv2023",
        "history",
        "photo",
        "children",
        "amazonratings",
        "arxiv",
    ]:
        dataset = UnDirDataset(data_name, data_root, 100, need_graph=need_graph)
    else:
        raise ValueError(f"Unsupported dataset: {data_name!r}")
    _normalize_dataset_split_indices(dataset)
    if logger:
        logger.info(f"Loaded dataset from {dataset.processed_file_paths}")

    # Always use processed semantic features instead of raw historical x.npy cache.
    feature_data_type = components_by_modality.get("text", "normal")
    if logger and is_composite_data_type(data_type):
        logger.info(f"Composite scenario components: {components}")
        logger.info(
            f"Composite semantic feature source: {feature_data_type}"
        )
    _overwrite_dataset_features(
        dataset=dataset,
        data_root=data_root,
        data_name=data_name,
        data_type=feature_data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        logger=logger,
    )

    dataset.component_data_types = list(components)
    dataset.applied_component_data_types = []

    if data_type == "normal":
        _attach_optional_artifact_features(
            dataset=dataset,
            data_root=data_root,
            data_name=data_name,
            data_type=data_type,
            node_ratio=node_ratio,
            edge_ratio=edge_ratio,
            modify_ratio=modify_ratio,
            logger=logger,
        )
        return dataset

    # `.graph` only caches the original dataset; scenario-specific text/edge/label
    # perturbations are injected here after the base dataset is loaded.
    if logger:
        logger.info(
            f"Applying quality degradation scenario: {data_type}, "
            f"node_ratio={node_ratio}, edge_ratio={edge_ratio}, modify_ratio={modify_ratio}..."
        )

    for component in ordered_components:
        modal, _ = parse_single_data_type(component)
        if modal == "text":
            _apply_text_component(
                dataset=dataset,
                data_root=data_root,
                data_name=data_name,
                component=component,
                node_ratio=node_ratio,
                modify_ratio=modify_ratio,
                logger=logger,
            )
        elif modal == "structure":
            _apply_structure_component(
                dataset=dataset,
                data_root=data_root,
                data_name=data_name,
                component=component,
                edge_ratio=edge_ratio,
                logger=logger,
            )
        elif modal == "label":
            _apply_label_component(
                dataset=dataset,
                data_root=data_root,
                data_name=data_name,
                component=component,
                node_ratio=node_ratio,
                logger=logger,
            )
        dataset.applied_component_data_types.append(component)

    optional_artifact_source = ordered_components[0]
    dataset.optional_artifact_source_data_type = optional_artifact_source
    fallback_data_types = (
        [optional_artifact_source]
        if is_composite_data_type(data_type)
        else None
    )

    _attach_optional_artifact_features(
        dataset=dataset,
        data_root=data_root,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        fallback_data_types=fallback_data_types,
        logger=logger,
    )
    _normalize_dataset_split_indices(dataset)
    return dataset
