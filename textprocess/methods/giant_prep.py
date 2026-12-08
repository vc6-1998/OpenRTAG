import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from textprocess.common.common_text import (
    load_dataset_for_scenario,
    normalize_scenario_args,
    save_array_artifact,
)
from utils.path import DEFAULT_DATA_ROOT


def _build_normalized_adjacency(dataset):
    row = dataset.edge.row.detach().cpu().numpy()
    col = dataset.edge.col.detach().cpu().numpy()
    num_nodes = int(dataset.num_node)
    data = np.ones_like(row, dtype=np.float32)
    adj = sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes), dtype=np.float32)
    adj = adj.maximum(adj.T)
    adj = adj + sp.eye(num_nodes, dtype=np.float32, format="csr")

    degrees = np.asarray(adj.sum(axis=1)).reshape(-1)
    degrees = np.maximum(degrees, 1.0)
    inv_sqrt_deg = np.power(degrees, -0.5, dtype=np.float32)
    d_inv_sqrt = sp.diags(inv_sqrt_deg)
    return d_inv_sqrt @ adj @ d_inv_sqrt


def _l2_normalize(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return features / norms


def build_giant_features(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    scales=(0, 1, 2),
):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )

    dataset = load_dataset_for_scenario(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    base_x = dataset.x.detach().cpu().numpy().astype(np.float32, copy=False)
    norm_adj = _build_normalized_adjacency(dataset)

    multi_scale_features = []
    propagated = base_x
    max_scale = max(scales)
    scale_to_feature = {0: _l2_normalize(base_x)}

    for scale in range(1, max_scale + 1):
        propagated = norm_adj @ propagated
        scale_to_feature[scale] = _l2_normalize(np.asarray(propagated, dtype=np.float32))

    for scale in scales:
        multi_scale_features.append(scale_to_feature[scale])

    giant_x = np.concatenate(multi_scale_features, axis=1).astype(np.float32, copy=False)
    return save_array_artifact(
        array=giant_x,
        filename="giant_x.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.giant_prep",
        extra={
            "method": "GIANT",
            "artifact_role": "graph_aware_semantic_feature",
            "scales": list(scales),
            "aggregation": "concat(self, 1hop, 2hop)",
            "source_feature": "processed/x.npy",
            "normalization": "D^-1/2 (A+I) D^-1/2 with per-scale l2 normalization",
        },
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="GIANT preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    build_giant_features(
        data_name=args.data,
        data_root=args.data_root,
        data_type=args.data_type,
        node_ratio=args.node_ratio,
        edge_ratio=args.edge_ratio,
        modify_ratio=args.modify_ratio,
    )
