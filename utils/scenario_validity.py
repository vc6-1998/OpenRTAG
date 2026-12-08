import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from dataprocess.undir import UnDirDataset
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT, resolve_data_root


SCENARIO_ORDER = [
    "normal",
    "text_sparsity",
    "text_noise",
    "text_imbalance",
    "structure_sparsity",
    "structure_noise",
    "structure_imbalance",
    "label_sparsity",
    "label_noise",
    "label_imbalance",
]


TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scenario_list_from_arg(values: Sequence[str] | None) -> List[str]:
    raw = list(values or ["all"])
    normalized = []
    for item in raw:
        token = str(item).strip().lower()
        if not token:
            continue
        normalized.append(token)
    if not normalized or "all" in normalized:
        return SCENARIO_ORDER.copy()
    unknown = [s for s in normalized if s not in SCENARIO_ORDER]
    if unknown:
        raise ValueError(f"Unsupported scenarios: {unknown}. Allowed: {SCENARIO_ORDER}")
    return normalized


def _ratio_tag(value: float) -> str:
    return str(value)


def _safe_float(value) -> float:
    return float(value) if value is not None else float("nan")


def _safe_ratio(num: float, den: float) -> float:
    if abs(float(den)) < 1e-12:
        return 0.0
    return float(num) / float(den)


def _tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def _text_lengths(text: str) -> Tuple[int, int]:
    text = str(text)
    return len(text), len(_tokenize(text))


def _sequence_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    # Lightweight token-order similarity proxy.
    from difflib import SequenceMatcher

    return float(SequenceMatcher(a=list(tokens_a), b=list(tokens_b)).ratio())


def _token_jaccard(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return _safe_ratio(inter, union)


def _gini(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.allclose(arr, 0.0):
        return 0.0
    arr = np.sort(np.clip(arr, 0.0, None))
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((np.sum((2 * index - n - 1) * arr)) / (n * np.sum(arr)))


def _normalized_entropy(counts: Sequence[int]) -> float:
    counts = np.asarray([c for c in counts if c > 0], dtype=np.float64)
    if counts.size == 0:
        return 0.0
    probs = counts / counts.sum()
    entropy = -np.sum(probs * np.log(probs + 1e-12))
    return float(entropy / np.log(len(probs))) if len(probs) > 1 else 0.0


def _unique_undirected_edges(edge_index) -> np.ndarray:
    arr = np.asarray(edge_index)
    if arr.ndim != 2:
        raise ValueError(f"edge_index must be 2D, got shape={arr.shape}")
    if arr.shape[0] == 2:
        src = arr[0].astype(np.int64, copy=False)
        dst = arr[1].astype(np.int64, copy=False)
    elif arr.shape[1] == 2:
        src = arr[:, 0].astype(np.int64, copy=False)
        dst = arr[:, 1].astype(np.int64, copy=False)
    else:
        raise ValueError(f"edge_index must have shape [2, E] or [E, 2], got {arr.shape}")

    src = src.reshape(-1)
    dst = dst.reshape(-1)
    keep = src != dst
    src = src[keep]
    dst = dst[keep]
    if src.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    undirected = np.stack([np.minimum(src, dst), np.maximum(src, dst)], axis=1)
    return np.unique(undirected, axis=0)


def _edge_set(edge_index) -> set[Tuple[int, int]]:
    edges = _unique_undirected_edges(edge_index)
    return {tuple(map(int, edge)) for edge in edges.tolist()}


def _adjacency_from_undirected_edges(num_nodes: int, undirected_edges: np.ndarray) -> csr_matrix:
    if undirected_edges.size == 0:
        return csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    src = undirected_edges[:, 0]
    dst = undirected_edges[:, 1]
    row = np.concatenate([src, dst])
    col = np.concatenate([dst, src])
    data = np.ones(row.shape[0], dtype=np.float32)
    return csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))


def _connected_stats(num_nodes: int, undirected_edges: np.ndarray) -> Dict[str, float]:
    adj = _adjacency_from_undirected_edges(num_nodes, undirected_edges)
    n_components, labels = connected_components(adj, directed=False, return_labels=True)
    if num_nodes == 0:
        return {
            "num_components": 0.0,
            "giant_component_ratio": 0.0,
        }
    component_sizes = np.bincount(labels, minlength=max(1, n_components))
    giant_ratio = _safe_ratio(component_sizes.max(initial=0), num_nodes)
    return {
        "num_components": float(n_components),
        "giant_component_ratio": float(giant_ratio),
    }


def _degree_stats(num_nodes: int, undirected_edges: np.ndarray) -> np.ndarray:
    degrees = np.zeros(num_nodes, dtype=np.int64)
    if undirected_edges.size == 0:
        return degrees
    np.add.at(degrees, undirected_edges[:, 0], 1)
    np.add.at(degrees, undirected_edges[:, 1], 1)
    return degrees


def _homophily(labels: np.ndarray, undirected_edges: np.ndarray) -> float:
    if undirected_edges.size == 0:
        return 0.0
    src = undirected_edges[:, 0]
    dst = undirected_edges[:, 1]
    return float(np.mean(labels[src] == labels[dst]))


def _minority_classes(labels: np.ndarray) -> List[int]:
    classes, counts = np.unique(labels, return_counts=True)
    if counts.size == 0:
        return []
    median_count = float(np.median(counts))
    minority = [int(c) for c, cnt in zip(classes, counts) if cnt < median_count]
    if minority:
        return minority
    order = np.argsort(counts)
    half = max(1, len(order) // 2)
    return [int(classes[i]) for i in order[:half]]


@dataclass
class CleanReference:
    dataset: UnDirDataset
    texts: np.ndarray
    labels: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    clean_edges: np.ndarray
    clean_edge_set: set
    clean_degrees: np.ndarray
    clean_structure_stats: Dict[str, float]


def load_clean_reference(data_name: str,
                         data_root: str | os.PathLike | None = None,
                         seed: int = 2025) -> CleanReference:
    data_root = str(resolve_data_root(data_root or DEFAULT_DATA_ROOT))
    seed_everything(seed)
    dataset = UnDirDataset(data_name, data_root, 100, need_graph=False)
    labels = dataset.y.detach().cpu().numpy() if torch.is_tensor(dataset.y) else np.asarray(dataset.y)
    clean_edges = _unique_undirected_edges(np.stack([dataset.edge.row, dataset.edge.col], axis=0))
    clean_edge_set = _edge_set(clean_edges)
    clean_degrees = _degree_stats(int(dataset.num_node), clean_edges)
    clean_structure_stats = {
        "num_edges_undirected": float(clean_edges.shape[0]),
        "avg_degree": float(clean_degrees.mean()) if clean_degrees.size else 0.0,
        "homophily": _homophily(labels, clean_edges),
        **_connected_stats(int(dataset.num_node), clean_edges),
    }
    return CleanReference(
        dataset=dataset,
        texts=np.asarray(dataset.texts, dtype=object),
        labels=np.asarray(labels, dtype=np.int64),
        train_idx=np.asarray(dataset.train_idx, dtype=np.int64),
        val_idx=np.asarray(dataset.val_idx, dtype=np.int64),
        test_idx=np.asarray(dataset.test_idx, dtype=np.int64),
        clean_edges=clean_edges,
        clean_edge_set=clean_edge_set,
        clean_degrees=clean_degrees,
        clean_structure_stats=clean_structure_stats,
    )


def _processed_text_path(data_root: str,
                         data_name: str,
                         scenario: str,
                         node_ratio: float,
                         modify_ratio: float) -> Path:
    modal, prob = scenario.split("_", 1)
    if modal != "text":
        raise ValueError(f"Expected text_* scenario, got {scenario}")
    return Path(data_root) / data_name / "processed" / prob / "text" / f"x_text_{_ratio_tag(node_ratio)}_{_ratio_tag(modify_ratio)}.npy"


def _processed_structure_path(data_root: str,
                              data_name: str,
                              scenario: str,
                              edge_ratio: float) -> Path:
    modal, prob = scenario.split("_", 1)
    if modal != "structure":
        raise ValueError(f"Expected structure_* scenario, got {scenario}")
    return Path(data_root) / data_name / "processed" / prob / "structure" / f"edge_index_{_ratio_tag(edge_ratio)}.npy"


def _processed_label_sparsity_path(data_root: str, data_name: str, node_ratio: float) -> Path:
    return Path(data_root) / data_name / "processed" / "sparsity" / "label" / f"y_{_ratio_tag(node_ratio)}.npy"


def _processed_label_noise_path(data_root: str, data_name: str, node_ratio: float) -> Path:
    return Path(data_root) / data_name / "processed" / "noise" / "label" / f"y_{_ratio_tag(node_ratio)}.npy"


def _processed_label_imbalance_mask_path(data_root: str, data_name: str, node_ratio: float) -> Path:
    return Path(data_root) / data_name / "processed" / "imbalance" / "label" / f"label_mask_{_ratio_tag(node_ratio)}.npy"


def _sample_indices(mask: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    indices = np.where(mask)[0]
    if len(indices) <= max_samples:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=max_samples, replace=False))


def _base_record(data_name: str,
                 scenario: str,
                 node_ratio: float,
                 edge_ratio: float,
                 modify_ratio: float,
                 seed: int) -> Dict:
    return {
        "dataset": data_name,
        "scenario": scenario,
        "node_ratio": float(node_ratio),
        "edge_ratio": float(edge_ratio),
        "modify_ratio": float(modify_ratio),
        "seed": int(seed),
        "statistics": {},
        "strictness": {},
        "expected_direction": {},
        "table4_primary_statistics": [],
        "notes": [],
    }


def _finalize_record(record: Dict) -> Dict:
    stats = record["statistics"]
    record["table4_internal_statistic"] = "; ".join(record.get("table4_primary_statistics", []))
    record["proxy_statistics"] = sorted(
        [k for k, v in record["strictness"].items() if v != "strict"]
    )
    record["strict_statistics"] = sorted(
        [k for k, v in record["strictness"].items() if v == "strict"]
    )
    record["statistics_count"] = len(stats)
    return record


def _compute_normal_stats(clean: CleanReference,
                          data_name: str,
                          node_ratio: float,
                          edge_ratio: float,
                          modify_ratio: float,
                          seed: int) -> Dict:
    record = _base_record(data_name, "normal", node_ratio, edge_ratio, modify_ratio, seed)
    texts = clean.texts
    token_counts = np.array([_text_lengths(t)[1] for t in texts], dtype=np.float64)
    char_lengths = np.array([_text_lengths(t)[0] for t in texts], dtype=np.float64)
    class_counts = np.bincount(clean.labels, minlength=int(clean.labels.max()) + 1 if clean.labels.size else 0)
    stats = record["statistics"]
    stats.update(
        {
            "avg_token_count": float(token_counts.mean()) if token_counts.size else 0.0,
            "avg_text_length": float(char_lengths.mean()) if char_lengths.size else 0.0,
            "fraction_empty_texts": float(np.mean(token_counts == 0)) if token_counts.size else 0.0,
            "num_edges_undirected": float(clean.clean_edges.shape[0]),
            "avg_degree": float(clean.clean_degrees.mean()) if clean.clean_degrees.size else 0.0,
            "num_components": float(clean.clean_structure_stats["num_components"]),
            "giant_component_ratio": float(clean.clean_structure_stats["giant_component_ratio"]),
            "homophily": float(clean.clean_structure_stats["homophily"]),
            "train_labeled_node_ratio": 1.0,
            "effective_supervision_budget": float(len(clean.train_idx)),
            "minority_ratio": float(class_counts.min() / class_counts.sum()) if class_counts.size and class_counts.sum() > 0 else 0.0,
            "imbalance_factor": float(class_counts.max() / max(1, class_counts[class_counts > 0].min())) if np.any(class_counts > 0) else 0.0,
            "class_distribution_gini_proxy": _gini(class_counts.tolist()),
        }
    )
    for key in stats:
        record["strictness"][key] = "strict" if "proxy" not in key else "proxy"
        record["expected_direction"][key] = "reference"
    record["table4_primary_statistics"] = [
        "avg_token_count",
        "avg_degree",
        "train_labeled_node_ratio",
    ]
    record["notes"].append("normal is the clean reference row; no perturbation-direction check is applied.")
    return _finalize_record(record)


def _compute_text_sparsity_stats(clean: CleanReference,
                                 data_root: str,
                                 data_name: str,
                                 node_ratio: float,
                                 edge_ratio: float,
                                 modify_ratio: float,
                                 seed: int) -> Dict:
    scenario = "text_sparsity"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_text_path(data_root, data_name, scenario, node_ratio, modify_ratio)
    degraded_texts = np.load(degraded_path, allow_pickle=True)
    clean_token_counts = np.array([_text_lengths(t)[1] for t in clean.texts], dtype=np.float64)
    degraded_token_counts = np.array([_text_lengths(t)[1] for t in degraded_texts], dtype=np.float64)
    clean_char_lengths = np.array([_text_lengths(t)[0] for t in clean.texts], dtype=np.float64)
    degraded_char_lengths = np.array([_text_lengths(t)[0] for t in degraded_texts], dtype=np.float64)
    modified = np.array([str(a) != str(b) for a, b in zip(clean.texts, degraded_texts)], dtype=bool)

    heavily_shortened = np.zeros_like(modified, dtype=bool)
    non_empty_clean = clean_token_counts > 0
    heavily_shortened[non_empty_clean] = degraded_token_counts[non_empty_clean] <= np.maximum(
        1.0, 0.25 * clean_token_counts[non_empty_clean]
    )

    stats = record["statistics"]
    stats.update(
        {
            "retained_text_ratio": float(np.mean(degraded_token_counts > 0)),
            "avg_token_count_clean": float(clean_token_counts.mean()) if clean_token_counts.size else 0.0,
            "avg_token_count_degraded": float(degraded_token_counts.mean()) if degraded_token_counts.size else 0.0,
            "avg_token_count_ratio": _safe_ratio(degraded_token_counts.mean(), clean_token_counts.mean() if clean_token_counts.size else 0.0),
            "avg_text_length_clean": float(clean_char_lengths.mean()) if clean_char_lengths.size else 0.0,
            "avg_text_length_degraded": float(degraded_char_lengths.mean()) if degraded_char_lengths.size else 0.0,
            "avg_text_length_ratio": _safe_ratio(degraded_char_lengths.mean(), clean_char_lengths.mean() if clean_char_lengths.size else 0.0),
            "fraction_heavily_shortened": float(np.mean(heavily_shortened)),
            "fraction_empty_texts": float(np.mean((degraded_token_counts == 0) & (clean_token_counts > 0))),
            "fraction_modified_texts": float(np.mean(modified)),
        }
    )
    record["strictness"].update(
        {k: "strict" for k in stats.keys()}
    )
    record["expected_direction"].update(
        {
            "retained_text_ratio": "down",
            "avg_token_count_ratio": "down",
            "avg_text_length_ratio": "down",
            "fraction_heavily_shortened": "up",
            "fraction_empty_texts": "up",
            "fraction_modified_texts": "up",
        }
    )
    record["table4_primary_statistics"] = ["retained_text_ratio", "avg_token_count_ratio"]
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_text_noise_stats(clean: CleanReference,
                              data_root: str,
                              data_name: str,
                              node_ratio: float,
                              edge_ratio: float,
                              modify_ratio: float,
                              seed: int,
                              max_pair_samples: int = 5000) -> Dict:
    scenario = "text_noise"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_text_path(data_root, data_name, scenario, node_ratio, modify_ratio)
    degraded_texts = np.load(degraded_path, allow_pickle=True)
    modified = np.array([str(a) != str(b) for a, b in zip(clean.texts, degraded_texts)], dtype=bool)
    sample_idx = _sample_indices(modified, max_pair_samples, seed)

    edit_scores = []
    semantic_scores = []
    for idx in sample_idx:
        clean_tokens = _tokenize(clean.texts[idx])
        degraded_tokens = _tokenize(degraded_texts[idx])
        edit_scores.append(1.0 - _sequence_similarity(clean_tokens, degraded_tokens))
        semantic_scores.append(_token_jaccard(clean_tokens, degraded_tokens))

    stats = record["statistics"]
    stats.update(
        {
            "fraction_modified_texts": float(np.mean(modified)),
            "token_edit_ratio_proxy": float(np.mean(edit_scores)) if edit_scores else 0.0,
            "semantic_similarity_proxy": float(np.mean(semantic_scores)) if semantic_scores else 1.0,
            "text_pair_sample_size": float(len(sample_idx)),
        }
    )
    record["strictness"].update(
        {
            "fraction_modified_texts": "strict",
            "token_edit_ratio_proxy": "proxy_sampled",
            "semantic_similarity_proxy": "proxy_sampled",
            "text_pair_sample_size": "strict",
        }
    )
    record["expected_direction"].update(
        {
            "fraction_modified_texts": "up",
            "token_edit_ratio_proxy": "up",
            "semantic_similarity_proxy": "down",
        }
    )
    record["table4_primary_statistics"] = ["semantic_similarity_proxy", "token_edit_ratio_proxy"]
    record["notes"].append(
        "semantic_similarity_proxy uses token Jaccard overlap on sampled modified texts; "
        "token_edit_ratio_proxy uses token-sequence edit similarity on the same sample."
    )
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_text_imbalance_stats(clean: CleanReference,
                                  data_root: str,
                                  data_name: str,
                                  node_ratio: float,
                                  edge_ratio: float,
                                  modify_ratio: float,
                                  seed: int) -> Dict:
    scenario = "text_imbalance"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_text_path(data_root, data_name, scenario, node_ratio, modify_ratio)
    degraded_texts = np.load(degraded_path, allow_pickle=True)
    labels = clean.labels
    minority_classes = _minority_classes(labels)
    minority_mask = np.isin(labels, minority_classes)
    majority_mask = ~minority_mask

    quality_scores = np.ones(len(clean.texts), dtype=np.float64)
    modified = np.array([str(a) != str(b) for a, b in zip(clean.texts, degraded_texts)], dtype=bool)
    for idx in np.where(modified)[0]:
        clean_tokens = _tokenize(clean.texts[idx])
        degraded_tokens = _tokenize(degraded_texts[idx])
        clean_count = max(1, len(clean_tokens))
        length_ratio = min(1.0, _safe_ratio(len(degraded_tokens), clean_count))
        lexical_overlap = _token_jaccard(clean_tokens, degraded_tokens)
        quality_scores[idx] = 0.5 * length_ratio + 0.5 * lexical_overlap

    class_quality = {}
    for c in np.unique(labels):
        mask = labels == c
        class_quality[int(c)] = float(np.mean(quality_scores[mask])) if np.any(mask) else 0.0

    minority_quality = float(np.mean(quality_scores[minority_mask])) if np.any(minority_mask) else 0.0
    majority_quality = float(np.mean(quality_scores[majority_mask])) if np.any(majority_mask) else 0.0

    stats = record["statistics"]
    stats.update(
        {
            "groupwise_text_quality_gap_proxy": float(majority_quality - minority_quality),
            "minority_group_text_quality_ratio": _safe_ratio(minority_quality, majority_quality if np.any(majority_mask) else 1.0),
            "classwise_text_quality_dispersion_proxy": float(np.std(list(class_quality.values()))) if class_quality else 0.0,
            "fraction_modified_texts": float(np.mean(modified)),
            "minority_class_count": float(len(minority_classes)),
        }
    )
    record["strictness"].update(
        {
            "groupwise_text_quality_gap_proxy": "proxy",
            "minority_group_text_quality_ratio": "proxy",
            "classwise_text_quality_dispersion_proxy": "proxy",
            "fraction_modified_texts": "strict",
            "minority_class_count": "strict",
        }
    )
    record["expected_direction"].update(
        {
            "groupwise_text_quality_gap_proxy": "up",
            "minority_group_text_quality_ratio": "down",
            "classwise_text_quality_dispersion_proxy": "up",
        }
    )
    record["table4_primary_statistics"] = ["groupwise_text_quality_gap_proxy", "minority_group_text_quality_ratio"]
    record["notes"].append(
        "text quality is approximated by 0.5 * retained-token-ratio + 0.5 * token-Jaccard similarity to clean text."
    )
    record["notes"].append(f"minority_classes={minority_classes}")
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_structure_sparsity_stats(clean: CleanReference,
                                      data_root: str,
                                      data_name: str,
                                      node_ratio: float,
                                      edge_ratio: float,
                                      modify_ratio: float,
                                      seed: int) -> Dict:
    scenario = "structure_sparsity"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_structure_path(data_root, data_name, scenario, edge_ratio)
    degraded_edges = _unique_undirected_edges(np.load(degraded_path))
    degraded_edge_set = _edge_set(degraded_edges)
    clean_edge_set = clean.clean_edge_set
    removed = len(clean_edge_set - degraded_edge_set)
    added = len(degraded_edge_set - clean_edge_set)
    degraded_degrees = _degree_stats(int(clean.dataset.num_node), degraded_edges)
    degraded_conn = _connected_stats(int(clean.dataset.num_node), degraded_edges)
    stats = record["statistics"]
    stats.update(
        {
            "removed_edge_ratio": _safe_ratio(removed, len(clean_edge_set)),
            "added_edge_ratio": _safe_ratio(added, len(clean_edge_set)),
            "avg_degree_clean": float(clean.clean_degrees.mean()) if clean.clean_degrees.size else 0.0,
            "avg_degree_degraded": float(degraded_degrees.mean()) if degraded_degrees.size else 0.0,
            "avg_degree_ratio": _safe_ratio(degraded_degrees.mean(), clean.clean_degrees.mean() if clean.clean_degrees.size else 0.0),
            "num_components_clean": float(clean.clean_structure_stats["num_components"]),
            "num_components_degraded": float(degraded_conn["num_components"]),
            "giant_component_ratio_clean": float(clean.clean_structure_stats["giant_component_ratio"]),
            "giant_component_ratio_degraded": float(degraded_conn["giant_component_ratio"]),
        }
    )
    record["strictness"].update({k: "strict" for k in stats.keys()})
    record["expected_direction"].update(
        {
            "removed_edge_ratio": "up",
            "avg_degree_ratio": "down",
            "num_components_degraded": "up",
            "giant_component_ratio_degraded": "down",
        }
    )
    record["table4_primary_statistics"] = ["removed_edge_ratio", "giant_component_ratio_degraded"]
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_structure_noise_stats(clean: CleanReference,
                                   data_root: str,
                                   data_name: str,
                                   node_ratio: float,
                                   edge_ratio: float,
                                   modify_ratio: float,
                                   seed: int) -> Dict:
    scenario = "structure_noise"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_structure_path(data_root, data_name, scenario, edge_ratio)
    degraded_edges = _unique_undirected_edges(np.load(degraded_path))
    degraded_edge_set = _edge_set(degraded_edges)
    clean_edge_set = clean.clean_edge_set
    added = len(degraded_edge_set - clean_edge_set)
    removed = len(clean_edge_set - degraded_edge_set)
    sym_diff = len(clean_edge_set ^ degraded_edge_set)
    hom_clean = clean.clean_structure_stats["homophily"]
    hom_deg = _homophily(clean.labels, degraded_edges)
    stats = record["statistics"]
    stats.update(
        {
            "added_noisy_edge_ratio": _safe_ratio(added, len(clean_edge_set)),
            "removed_edge_ratio": _safe_ratio(removed, len(clean_edge_set)),
            "structural_corruption_ratio": _safe_ratio(sym_diff, len(clean_edge_set)),
            "homophily_clean": float(hom_clean),
            "homophily_degraded": float(hom_deg),
            "homophily_shift": float(hom_deg - hom_clean),
            "label_consistency_score": float(hom_deg),
        }
    )
    record["strictness"].update({k: "strict" for k in stats.keys()})
    record["expected_direction"].update(
        {
            "added_noisy_edge_ratio": "up",
            "structural_corruption_ratio": "up",
            "homophily_shift": "down",
            "label_consistency_score": "down",
        }
    )
    record["table4_primary_statistics"] = ["added_noisy_edge_ratio", "homophily_shift"]
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_structure_imbalance_stats(clean: CleanReference,
                                       data_root: str,
                                       data_name: str,
                                       node_ratio: float,
                                       edge_ratio: float,
                                       modify_ratio: float,
                                       seed: int) -> Dict:
    scenario = "structure_imbalance"
    record = _base_record(data_name, scenario, node_ratio, edge_ratio, modify_ratio, seed)
    degraded_path = _processed_structure_path(data_root, data_name, scenario, edge_ratio)
    degraded_edges = _unique_undirected_edges(np.load(degraded_path))
    degraded_degrees = _degree_stats(int(clean.dataset.num_node), degraded_edges)
    clean_degrees = clean.clean_degrees.astype(np.float64)
    n = len(clean_degrees)
    if n == 0:
        low_mask = np.zeros(0, dtype=bool)
        high_mask = np.zeros(0, dtype=bool)
    else:
        q25 = np.percentile(clean_degrees, 25)
        q75 = np.percentile(clean_degrees, 75)
        low_mask = clean_degrees <= q25
        high_mask = clean_degrees >= q75

    clean_low = float(clean_degrees[low_mask].mean()) if np.any(low_mask) else 0.0
    clean_high = float(clean_degrees[high_mask].mean()) if np.any(high_mask) else 0.0
    degraded_low = float(degraded_degrees[low_mask].mean()) if np.any(low_mask) else 0.0
    degraded_high = float(degraded_degrees[high_mask].mean()) if np.any(high_mask) else 0.0

    stats = record["statistics"]
    stats.update(
        {
            "degree_gini_clean_proxy": _gini(clean_degrees.tolist()),
            "degree_gini_degraded_proxy": _gini(degraded_degrees.tolist()),
            "degree_gini_shift_proxy": _gini(degraded_degrees.tolist()) - _gini(clean_degrees.tolist()),
            "low_high_degree_support_ratio_clean_proxy": _safe_ratio(clean_low, clean_high),
            "low_high_degree_support_ratio_degraded_proxy": _safe_ratio(degraded_low, degraded_high),
            "low_high_degree_gap_clean_proxy": float(clean_high - clean_low),
            "low_high_degree_gap_degraded_proxy": float(degraded_high - degraded_low),
        }
    )
    record["strictness"].update({k: "proxy" for k in stats.keys()})
    record["expected_direction"].update(
        {
            "degree_gini_degraded_proxy": "up",
            "degree_gini_shift_proxy": "up",
            "low_high_degree_support_ratio_degraded_proxy": "down",
            "low_high_degree_gap_degraded_proxy": "up",
        }
    )
    record["table4_primary_statistics"] = ["degree_gini_degraded_proxy", "low_high_degree_support_ratio_degraded_proxy"]
    record["notes"].append(
        "structure_imbalance is summarized with degree-distribution proxies; "
        "support-ratio uses bottom-quartile vs top-quartile nodes defined on the clean graph."
    )
    record["notes"].append(f"source_artifact={degraded_path}")
    return _finalize_record(record)


def _compute_label_sparsity_stats(clean: CleanReference,
                                  data_root: str,
                                  data_name: str,
                                  node_ratio: float,
                                  edge_ratio: float,
                                  modify_ratio: float,
                                  seed: int) -> Dict:
    record = _base_record(data_name, "label_sparsity", node_ratio, edge_ratio, modify_ratio, seed)
    sparse_path = _processed_label_sparsity_path(data_root, data_name, node_ratio)
    sparse_labels = np.load(sparse_path)
    train_sparse = sparse_labels[clean.train_idx]
    labeled_ratio_train = float(np.mean(train_sparse != -1)) if len(train_sparse) else 0.0
    budget = int(np.sum(train_sparse != -1))
    stats = record["statistics"]
    stats.update(
        {
            "labeled_node_ratio_train": labeled_ratio_train,
            "effective_supervision_budget": float(budget),
            "removed_label_ratio_train": float(1.0 - labeled_ratio_train),
            "original_train_budget": float(len(clean.train_idx)),
        }
    )
    record["strictness"].update({k: "strict" for k in stats.keys()})
    record["expected_direction"].update(
        {
            "labeled_node_ratio_train": "down",
            "effective_supervision_budget": "down",
            "removed_label_ratio_train": "up",
        }
    )
    record["table4_primary_statistics"] = ["labeled_node_ratio_train", "effective_supervision_budget"]
    record["notes"].append("label_sparsity is measured on the clean training split because supervision is only consumed there during training.")
    record["notes"].append(f"source_artifact={sparse_path}")
    return _finalize_record(record)


def _compute_label_noise_stats(clean: CleanReference,
                               data_root: str,
                               data_name: str,
                               node_ratio: float,
                               edge_ratio: float,
                               modify_ratio: float,
                               seed: int) -> Dict:
    record = _base_record(data_name, "label_noise", node_ratio, edge_ratio, modify_ratio, seed)
    noise_path = _processed_label_noise_path(data_root, data_name, node_ratio)
    noisy_labels = np.load(noise_path)
    clean_train = clean.labels[clean.train_idx]
    noisy_train = noisy_labels[clean.train_idx]
    flipped = noisy_train != clean_train
    stats = record["statistics"]
    stats.update(
        {
            "flipped_label_ratio_train": float(np.mean(flipped)) if len(flipped) else 0.0,
            "label_consistency_score_train": float(np.mean(~flipped)) if len(flipped) else 1.0,
            "effective_supervision_budget": float(len(clean.train_idx)),
        }
    )
    record["strictness"].update({k: "strict" for k in stats.keys()})
    record["expected_direction"].update(
        {
            "flipped_label_ratio_train": "up",
            "label_consistency_score_train": "down",
        }
    )
    record["table4_primary_statistics"] = ["flipped_label_ratio_train", "label_consistency_score_train"]
    record["notes"].append("label_noise is measured on the clean training split because the training pipeline only injects noisy labels into train nodes.")
    record["notes"].append(f"source_artifact={noise_path}")
    return _finalize_record(record)


def _compute_label_imbalance_stats(clean: CleanReference,
                                   data_root: str,
                                   data_name: str,
                                   node_ratio: float,
                                   edge_ratio: float,
                                   modify_ratio: float,
                                   seed: int) -> Dict:
    record = _base_record(data_name, "label_imbalance", node_ratio, edge_ratio, modify_ratio, seed)
    mask_path = _processed_label_imbalance_mask_path(data_root, data_name, node_ratio)
    label_mask = np.load(mask_path)
    keep_mask = label_mask.astype(bool)
    kept_labels = clean.labels[keep_mask]
    clean_counts = np.bincount(clean.labels, minlength=int(clean.labels.max()) + 1 if clean.labels.size else 0)
    kept_counts = np.bincount(kept_labels, minlength=clean_counts.shape[0]) if clean_counts.size else np.array([], dtype=np.int64)
    positive_counts = kept_counts[kept_counts > 0]

    minority_ratio = float(positive_counts.min() / positive_counts.sum()) if positive_counts.size else 0.0
    imbalance_factor = float(positive_counts.max() / positive_counts.min()) if positive_counts.size else 0.0
    stats = record["statistics"]
    stats.update(
        {
            "kept_node_ratio": float(np.mean(keep_mask)),
            "minority_ratio": minority_ratio,
            "imbalance_factor": imbalance_factor,
            "long_tail_severity_proxy": _gini(kept_counts.tolist()),
            "class_entropy_normalized_proxy": _normalized_entropy(kept_counts.tolist()),
        }
    )
    record["strictness"].update(
        {
            "kept_node_ratio": "strict",
            "minority_ratio": "strict",
            "imbalance_factor": "strict",
            "long_tail_severity_proxy": "proxy",
            "class_entropy_normalized_proxy": "proxy",
        }
    )
    record["expected_direction"].update(
        {
            "kept_node_ratio": "down",
            "minority_ratio": "down",
            "imbalance_factor": "up",
            "long_tail_severity_proxy": "up",
            "class_entropy_normalized_proxy": "down",
        }
    )
    record["table4_primary_statistics"] = ["minority_ratio", "imbalance_factor"]
    record["notes"].append(
        "label_imbalance uses the saved node-retention mask before any downstream re-splitting; "
        "long_tail_severity_proxy is a class-count Gini statistic."
    )
    record["notes"].append(f"source_artifact={mask_path}")
    return _finalize_record(record)


def compute_scenario_validity_record(clean: CleanReference,
                                     data_root: str,
                                     data_name: str,
                                     scenario: str,
                                     node_ratio: float,
                                     edge_ratio: float,
                                     modify_ratio: float,
                                     seed: int = 2025) -> Dict:
    data_root = str(resolve_data_root(data_root or DEFAULT_DATA_ROOT))
    if scenario == "normal":
        return _compute_normal_stats(clean, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "text_sparsity":
        return _compute_text_sparsity_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "text_noise":
        return _compute_text_noise_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "text_imbalance":
        return _compute_text_imbalance_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "structure_sparsity":
        return _compute_structure_sparsity_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "structure_noise":
        return _compute_structure_noise_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "structure_imbalance":
        return _compute_structure_imbalance_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "label_sparsity":
        return _compute_label_sparsity_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "label_noise":
        return _compute_label_noise_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    if scenario == "label_imbalance":
        return _compute_label_imbalance_stats(clean, data_root, data_name, node_ratio, edge_ratio, modify_ratio, seed)
    raise ValueError(f"Unsupported scenario: {scenario}")


def flatten_record_for_tsv(record: Dict) -> Dict[str, object]:
    flat: Dict[str, object] = {}
    for key in ("dataset", "scenario", "node_ratio", "edge_ratio", "modify_ratio", "seed",
                "table4_internal_statistic", "statistics_count"):
        flat[key] = record.get(key)
    for key, value in record.get("statistics", {}).items():
        flat[f"stat__{key}"] = value
    for key, value in record.get("strictness", {}).items():
        flat[f"strictness__{key}"] = value
    for key, value in record.get("expected_direction", {}).items():
        flat[f"expected__{key}"] = value
    flat["notes"] = json.dumps(record.get("notes", []), ensure_ascii=True)
    flat["table4_primary_statistics"] = json.dumps(record.get("table4_primary_statistics", []), ensure_ascii=True)
    flat["proxy_statistics"] = json.dumps(record.get("proxy_statistics", []), ensure_ascii=True)
    flat["strict_statistics"] = json.dumps(record.get("strict_statistics", []), ensure_ascii=True)
    return flat


def write_json(path: str | os.PathLike, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


def write_tsv(path: str | os.PathLike, rows: Sequence[Dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                all_keys.append(key)
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(all_keys) + "\n")
        for row in rows:
            values = []
            for key in all_keys:
                value = row.get(key, "")
                if isinstance(value, float):
                    if math.isnan(value):
                        values.append("")
                    else:
                        values.append(f"{value:.10g}")
                else:
                    values.append(str(value))
            f.write("\t".join(values) + "\n")


def default_output_dir() -> Path:
    return DEFAULT_LOG_ROOT / "scenario_validity"
