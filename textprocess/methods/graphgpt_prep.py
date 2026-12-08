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
from textprocess.common.embedding_utils import encode_texts
from textprocess.common.model_paths import get_default_sbert_path
from utils.artifacts import resolve_artifact_path
from utils.path import DEFAULT_DATA_ROOT
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_SBERT_PATH = get_default_sbert_path()


def _build_undirected_adjacency_lists(dataset):
    row = dataset.edge.row.detach().cpu().numpy().astype(np.int64, copy=False)
    col = dataset.edge.col.detach().cpu().numpy().astype(np.int64, copy=False)
    num_nodes = int(dataset.num_node)

    adjacency_lists = [[] for _ in range(num_nodes)]
    for src, dst in zip(row, col):
        if src == dst:
            continue
        adjacency_lists[src].append(dst)
        adjacency_lists[dst].append(src)

    deduped = []
    for neighbors in adjacency_lists:
        if not neighbors:
            deduped.append([])
            continue
        deduped.append(sorted(set(neighbors)))
    return deduped


def _truncate_text(text, max_chars):
    text = str(text).replace("\n", " ").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ..."


def _sample_hops(adjacency_lists, center_idx, hop1_k=4, hop2_k=4):
    hop1 = adjacency_lists[center_idx][:hop1_k]
    hop2 = []
    seen = {center_idx}
    seen.update(hop1)
    for n1 in hop1:
        for n2 in adjacency_lists[n1]:
            if n2 in seen:
                continue
            hop2.append(n2)
            seen.add(n2)
            if len(hop2) >= hop2_k:
                break
        if len(hop2) >= hop2_k:
            break
    return hop1, hop2


def _format_label_candidates(class_names):
    if not class_names:
        return "unknown"
    return ", ".join(class_names)


def _build_graph_instruction(center_idx, center_text, hop1_items, hop2_items, class_names):
    pieces = [
        "You are a graph instruction model for node classification.",
        "Task: infer the category of the center node.",
        f"Candidate labels: {_format_label_candidates(class_names)}",
        "<graph>",
        f"<center id=\"{center_idx}\">{center_text}</center>",
        "<hop1_neighbors>",
    ]
    if hop1_items:
        pieces.extend(hop1_items)
    else:
        pieces.append("<none/>")
    pieces.append("</hop1_neighbors>")
    pieces.append("<hop2_neighbors>")
    if hop2_items:
        pieces.extend(hop2_items)
    else:
        pieces.append("<none/>")
    pieces.append("</hop2_neighbors>")
    pieces.append("</graph>")
    pieces.append(
        "Instruction: reason over center text and neighborhood context, then output the most likely label."
    )
    return "\n".join(pieces)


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


def run_generate_prompt_text(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    hop1_k=4,
    hop2_k=4,
    text_max_chars=200,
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
    texts = [str(t) for t in dataset.texts]
    class_names = list(getattr(dataset, "class_name", []))
    adjacency_lists = _build_undirected_adjacency_lists(dataset)

    instructions = []
    for node_idx in range(int(dataset.num_node)):
        hop1, hop2 = _sample_hops(
            adjacency_lists=adjacency_lists,
            center_idx=node_idx,
            hop1_k=max(0, int(hop1_k)),
            hop2_k=max(0, int(hop2_k)),
        )
        center_text = _truncate_text(texts[node_idx], max_chars=int(text_max_chars))
        hop1_items = [
            f"<node id=\"{nei}\">{_truncate_text(texts[nei], max_chars=int(text_max_chars))}</node>"
            for nei in hop1
        ]
        hop2_items = [
            f"<node id=\"{nei}\">{_truncate_text(texts[nei], max_chars=int(text_max_chars))}</node>"
            for nei in hop2
        ]
        instructions.append(
            _build_graph_instruction(
                center_idx=node_idx,
                center_text=center_text,
                hop1_items=hop1_items,
                hop2_items=hop2_items,
                class_names=class_names,
            )
        )

    return save_array_artifact(
        array=np.array(instructions, dtype=object),
        filename="graphgpt_x_text_instruction.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.graphgpt_prep",
        extra={
            "method": "GraphGPT",
            "artifact_role": "instruction_text",
            "hop1_k": int(hop1_k),
            "hop2_k": int(hop2_k),
            "text_max_chars": int(text_max_chars),
        },
    )


def run_embed_prompted(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    embedding_model_path=None,
    device="cuda",
    batch_size=256,
    graph_mix_ratio=0.5,
    graph_mix_steps=1,
):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    embedding_model_path = embedding_model_path or DEFAULT_SBERT_PATH

    instruction_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="graphgpt_x_text_instruction.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not Path(instruction_path).exists():
        raise FileNotFoundError(
            f"Missing instruction text artifact: {instruction_path}. "
            "Please run --mode generate_text first."
        )

    instruction_texts = np.load(instruction_path, allow_pickle=True)
    instruction_embeddings = encode_texts(
        texts=instruction_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    ).astype(np.float32, copy=False)

    dataset = load_dataset_for_scenario(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    norm_adj = _build_normalized_adjacency(dataset)

    smoothed = instruction_embeddings
    mix_steps = max(0, int(graph_mix_steps))
    for _ in range(mix_steps):
        smoothed = norm_adj @ smoothed
    smoothed = np.asarray(smoothed, dtype=np.float32)

    ratio = float(graph_mix_ratio)
    ratio = min(max(ratio, 0.0), 1.0)
    graphgpt_x = (1.0 - ratio) * instruction_embeddings + ratio * smoothed
    graphgpt_x = _l2_normalize(graphgpt_x).astype(np.float32, copy=False)

    return save_array_artifact(
        array=graphgpt_x,
        filename="graphgpt_x.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.graphgpt_prep",
        extra={
            "method": "GraphGPT",
            "artifact_role": "instruction_semantic_feature",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "graphgpt_x_text_instruction.npy",
            "device": device,
            "batch_size": int(batch_size),
            "graph_mix_ratio": ratio,
            "graph_mix_steps": mix_steps,
            "normalization": "row_l2",
        },
    )


def prepare_graphgpt_artifacts(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    embedding_model_path=None,
    device="cuda",
    embedding_batch_size=256,
    graph_mix_ratio=0.5,
    graph_mix_steps=1,
    hop1_k=4,
    hop2_k=4,
    text_max_chars=200,
):
    run_generate_prompt_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        hop1_k=hop1_k,
        hop2_k=hop2_k,
        text_max_chars=text_max_chars,
    )
    return run_embed_prompted(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        embedding_model_path=embedding_model_path,
        device=device,
        batch_size=embedding_batch_size,
        graph_mix_ratio=graph_mix_ratio,
        graph_mix_steps=graph_mix_steps,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="GraphGPT preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=["generate_text", "embed_generated", "prepare"],
        default="prepare",
        help="Which GraphGPT preprocessing stage to run",
    )
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(parser, default_device="cuda", device_help="Embedding device")
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--graph_mix_ratio", type=float, default=0.5)
    parser.add_argument("--graph_mix_steps", type=int, default=1)
    parser.add_argument("--hop1_k", type=int, default=4)
    parser.add_argument("--hop2_k", type=int, default=4)
    parser.add_argument("--text_max_chars", type=int, default=200)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    args.device = resolve_device_spec(args.device, args.gpu_id)
    common_kwargs = {
        "data_name": args.data,
        "data_root": args.data_root,
        "data_type": args.data_type,
        "node_ratio": args.node_ratio,
        "edge_ratio": args.edge_ratio,
        "modify_ratio": args.modify_ratio,
    }
    if args.mode == "generate_text":
        run_generate_prompt_text(
            **common_kwargs,
            hop1_k=args.hop1_k,
            hop2_k=args.hop2_k,
            text_max_chars=args.text_max_chars,
        )
    elif args.mode == "embed_generated":
        run_embed_prompted(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.embedding_batch_size,
            graph_mix_ratio=args.graph_mix_ratio,
            graph_mix_steps=args.graph_mix_steps,
        )
    else:
        prepare_graphgpt_artifacts(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            embedding_batch_size=args.embedding_batch_size,
            graph_mix_ratio=args.graph_mix_ratio,
            graph_mix_steps=args.graph_mix_steps,
            hop1_k=args.hop1_k,
            hop2_k=args.hop2_k,
            text_max_chars=args.text_max_chars,
        )
