import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Allow "debug current file" execution from IDE without requiring PYTHONPATH setup.
if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from textprocess.common.common_pairwise_llm import (
    format_binary_edge_prompt,
    parse_binary_connection_decision,
)
from textprocess.common.common_text import (
    generate_chat_responses,
    load_causal_lm,
    load_dataset_for_scenario,
    normalize_scenario_args,
)
from textprocess.common.model_paths import (
    get_default_llama_path,
    get_default_sbert_path,
)
from utils.path import DEFAULT_DATA_ROOT
from utils.artifacts import get_artifact_path
from utils.artifacts import write_artifact_metadata
from utils.llm.prompt_utils import get_prompt_template
from utils.device import add_device_arguments, resolve_device_spec


GAUGLLM_EXPERT_NAMES = ("raw", "idr", "sar", "sas")
DEFAULT_GAUGLLM_EXPERTS_FILE = "gaugllm_experts.pkl"
DEFAULT_GAUGLLM_EDGE_ACTIONS_FILE = "gaugllm_edge_actions.npy"
DEFAULT_LLAMA_PATH = get_default_llama_path()
DEFAULT_SBERT_PATH = get_default_sbert_path()


def get_gaugllm_experts_path(data_name,
                             data_root=str(DEFAULT_DATA_ROOT),
                             data_type="normal",
                             node_ratio=0.2,
                             edge_ratio=0.4,
                             modify_ratio=0.8,
                             filename=DEFAULT_GAUGLLM_EXPERTS_FILE,
                             create=False):
    return get_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename=filename,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=create,
    )


def get_gaugllm_edge_actions_path(data_name,
                                  data_root=str(DEFAULT_DATA_ROOT),
                                  data_type="normal",
                                  node_ratio=0.2,
                                  edge_ratio=0.4,
                                  modify_ratio=0.8,
                                  filename=DEFAULT_GAUGLLM_EDGE_ACTIONS_FILE,
                                  create=False):
    return get_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename=filename,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=create,
    )


def build_gaugllm_expert_payload(texts, embeddings=None):
    """Build the minimal expert artifact used by the future GAugLLM pipeline.

    Payload schema:
    {
      "expert_names": ["raw", "idr", "sar", "sas"],
      "texts": [
        {"raw": str, "idr": str, "sar": str, "sas": str},
        ...
      ],
      "embeddings": np.ndarray | None   # [num_nodes, 4, hidden_dim]
    }
    """
    return {
        "expert_names": list(GAUGLLM_EXPERT_NAMES),
        "texts": texts,
        "embeddings": embeddings,
    }


def save_gaugllm_experts(save_path, texts, embeddings=None):
    with open(save_path, "wb") as file:
        pickle.dump(build_gaugllm_expert_payload(texts, embeddings), file)


def load_gaugllm_experts(load_path):
    with open(load_path, "rb") as file:
        payload = pickle.load(file)
    return payload


def save_gaugllm_edge_actions(save_path, actions):
    """Save edge actions as [[u, v, action], ...], where action in {1, -1}."""
    np.save(save_path, np.asarray(actions, dtype=np.int64))


def _safe_text(text, max_chars=None):
    text = "" if text is None else str(text)
    text = " ".join(text.split())
    if max_chars is not None:
        return text[:max_chars]
    return text


def _adjacency_to_neighbors(adj, num_nodes):
    rows, cols = adj.nonzero()
    neighbors = [[] for _ in range(num_nodes)]
    for u, v in zip(rows, cols):
        if u != v:
            neighbors[int(u)].append(int(v))
    return neighbors


def _build_degree_context(neighbors):
    degrees = np.array([len(item) for item in neighbors], dtype=np.int64)
    if len(degrees) == 0:
        return degrees, 0, 0
    tail_cut = int(np.percentile(degrees, 33))
    head_cut = int(np.percentile(degrees, 66))
    return degrees, tail_cut, head_cut


def _to_dense_adjacency(adj):
    if sp.issparse(adj):
        return np.asarray(adj.todense(), dtype=np.float32)
    return np.asarray(adj, dtype=np.float32)


def _compute_structure_similarity(adj):
    dense_adj = _to_dense_adjacency(adj)
    np.fill_diagonal(dense_adj, 0.0)

    row_norm = np.linalg.norm(dense_adj, axis=1, keepdims=True)
    row_norm[row_norm == 0] = 1.0
    normalized = dense_adj / row_norm
    sim = normalized @ normalized.T
    np.fill_diagonal(sim, -1.0)
    return dense_adj, sim


def _generate_edge_candidates(adj,
                              k_candidates=10,
                              sample_ratio=0.5,
                              seed=0):
    dense_adj, structure_sim = _compute_structure_similarity(adj)
    num_nodes = dense_adj.shape[0]

    rng = np.random.default_rng(seed)
    sample_size = max(1, int(num_nodes * sample_ratio))
    sampled_nodes = rng.choice(num_nodes, size=sample_size, replace=False)

    candidates = {}
    for u in sampled_nodes:
        row_sim = structure_sim[u].copy()
        neighbors = np.where(dense_adj[u] > 0)[0]
        neighbors = neighbors[neighbors != u]
        disconnected = np.where(dense_adj[u] == 0)[0]
        disconnected = disconnected[disconnected != u]

        if len(neighbors) > 0:
            order = neighbors[np.argsort(row_sim[neighbors])]
            for v in order[:k_candidates]:
                key = tuple(sorted((int(u), int(v))))
                candidates.setdefault(key, "del")

        if len(disconnected) > 0:
            order = disconnected[np.argsort(row_sim[disconnected])[::-1]]
            for v in order[:k_candidates]:
                key = tuple(sorted((int(u), int(v))))
                candidates.setdefault(key, "add")

    return candidates


def _sample_neighbor_text_block(texts, neighbors, node_id, max_neighbors=10, max_chars=1200):
    sampled = neighbors[node_id][:max_neighbors]
    if not sampled:
        return "No neighbor text is available for this node."

    parts = []
    used_chars = 0
    for idx, nbr in enumerate(sampled, start=1):
        text = _safe_text(texts[nbr], max_chars=max_chars)
        if not text:
            continue
        chunk = f"[Neighbor {idx}] {text}"
        if used_chars + len(chunk) > max_chars:
            break
        parts.append(chunk)
        used_chars += len(chunk)
    return "\n".join(parts) if parts else "No neighbor text is available for this node."


def build_gaugllm_prompt_bundle(texts,
                                neighbors,
                                node_id,
                                degrees,
                                tail_cut,
                                head_cut,
                                max_node_chars=1500,
                                max_neighbor_chars=1200,
                                max_neighbors=10):
    node_text = _safe_text(texts[node_id], max_chars=max_node_chars)
    node_degree = int(degrees[node_id])
    neighbor_block = _sample_neighbor_text_block(
        texts=texts,
        neighbors=neighbors,
        node_id=node_id,
        max_neighbors=max_neighbors,
        max_chars=max_neighbor_chars,
    )

    raw_text = node_text

    idr_prompt = (
        "You are improving text augmentation for a text-attributed graph.\n"
        f"Node degree: {node_degree}. Head nodes have degree > {head_cut}.\n"
        "Read the following node text and infer its most likely topic or class. "
        "Give a concise reasoning-focused rewrite that preserves the original semantics "
        "while making the key category clues explicit.\n\n"
        f"Original text:\n{node_text}\n"
    )
    sar_prompt = (
        "You are improving text augmentation for a text-attributed graph.\n"
        f"Node degree: {node_degree}. Tail nodes have degree < {tail_cut}.\n"
        "Use both the node text and sampled neighbor texts to produce a concise, "
        "reasoning-focused rewrite of the node text. Preserve the original semantics, "
        "but incorporate useful structural clues from neighbors when they help.\n\n"
        f"Node text:\n{node_text}\n\n"
        f"Sampled neighbor texts:\n{neighbor_block}\n"
    )
    sas_prompt = (
        "You are improving text augmentation for a text-attributed graph.\n"
        f"Node degree: {node_degree}. Mid nodes roughly fall between {tail_cut} and {head_cut}.\n"
        "Use the node text and sampled neighbor texts to write a compact summary of the node. "
        "Keep the semantics faithful, emphasize the central topic, and include structurally "
        "helpful context only when relevant.\n\n"
        f"Node text:\n{node_text}\n\n"
        f"Sampled neighbor texts:\n{neighbor_block}\n"
    )

    return {
        "raw": raw_text,
        "idr_prompt": idr_prompt,
        "sar_prompt": sar_prompt,
        "sas_prompt": sas_prompt,
    }


def run_prompt_experts(data_name,
                       data_root=str(DEFAULT_DATA_ROOT),
                       data_type="normal",
                       node_ratio=None,
                       edge_ratio=None,
                       modify_ratio=None,
                       llm_model_path=None,
                       device=None,
                       batch_size=4,
                       expert_max_new_tokens=160,
                       max_node_chars=1500,
                       max_neighbor_chars=1200,
                       max_neighbors=10):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    llm_model_path = llm_model_path or DEFAULT_LLAMA_PATH

    dataset = load_dataset_for_scenario(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    texts = list(dataset.texts)
    neighbors = _adjacency_to_neighbors(dataset.adj, dataset.num_node)
    degrees, tail_cut, head_cut = _build_degree_context(neighbors)

    prompt_bundles = [
        build_gaugllm_prompt_bundle(
            texts=texts,
            neighbors=neighbors,
            node_id=node_id,
            degrees=degrees,
            tail_cut=tail_cut,
            head_cut=head_cut,
            max_node_chars=max_node_chars,
            max_neighbor_chars=max_neighbor_chars,
            max_neighbors=max_neighbors,
        )
        for node_id in range(dataset.num_node)
    ]

    tokenizer, model = load_causal_lm(llm_model_path, device=device)

    idr_responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=[item["idr_prompt"] for item in prompt_bundles],
        batch_size=batch_size,
        max_new_tokens=expert_max_new_tokens,
        progress_desc="GAugLLM IDR",
    )
    sar_responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=[item["sar_prompt"] for item in prompt_bundles],
        batch_size=batch_size,
        max_new_tokens=expert_max_new_tokens,
        progress_desc="GAugLLM SAR",
    )
    sas_responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=[item["sas_prompt"] for item in prompt_bundles],
        batch_size=batch_size,
        max_new_tokens=expert_max_new_tokens,
        progress_desc="GAugLLM SAS",
    )

    expert_texts = []
    for idx in range(dataset.num_node):
        expert_texts.append({
            "raw": prompt_bundles[idx]["raw"],
            "idr": _safe_text(idr_responses[idx]),
            "sar": _safe_text(sar_responses[idx]),
            "sas": _safe_text(sas_responses[idx]),
        })

    save_path = get_gaugllm_experts_path(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=True,
    )
    save_gaugllm_experts(save_path, texts=expert_texts, embeddings=None)
    write_artifact_metadata(
        save_path,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.gaugllm_prep",
        extra={
            "method": "GAugLLM",
            "llm_model_path": llm_model_path,
            "max_neighbors": max_neighbors,
            "tail_degree_cut": tail_cut,
            "head_degree_cut": head_cut,
            "expert_names": list(GAUGLLM_EXPERT_NAMES),
        },
    )
    return save_path


def run_expert_embedding(data_name,
                         data_root=str(DEFAULT_DATA_ROOT),
                         data_type="normal",
                         node_ratio=None,
                         edge_ratio=None,
                         modify_ratio=None,
                         embedding_model_path=None,
                         device="cuda",
                         batch_size=256):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    embedding_model_path = embedding_model_path or DEFAULT_SBERT_PATH
    from textprocess.common.embedding_utils import encode_texts

    load_path = get_gaugllm_experts_path(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=False,
    )
    payload = load_gaugllm_experts(load_path)
    texts = payload["texts"]

    flat_texts = []
    for item in texts:
        for expert_name in GAUGLLM_EXPERT_NAMES:
            flat_texts.append(_safe_text(item.get(expert_name, "")))

    flat_embeddings = encode_texts(
        texts=flat_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )
    hidden_dim = flat_embeddings.shape[1]
    payload["embeddings"] = flat_embeddings.reshape(len(texts), len(GAUGLLM_EXPERT_NAMES), hidden_dim)

    save_gaugllm_experts(load_path, texts=payload["texts"], embeddings=payload["embeddings"])
    write_artifact_metadata(
        load_path,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.gaugllm_prep",
        extra={
            "method": "GAugLLM",
            "embedding_model_path": embedding_model_path,
            "expert_names": list(GAUGLLM_EXPERT_NAMES),
        },
    )
    return load_path


def run_edge_actions(data_name,
                     data_root=str(DEFAULT_DATA_ROOT),
                     data_type="normal",
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     llm_model_path=None,
                     device=None,
                     batch_size=16,
                     edge_max_new_tokens=12,
                     k_candidates=10,
                     sample_ratio=0.5,
                     seed=0):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    llm_model_path = llm_model_path or DEFAULT_LLAMA_PATH

    dataset = load_dataset_for_scenario(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    texts = list(dataset.texts)
    candidates = _generate_edge_candidates(
        dataset.adj,
        k_candidates=k_candidates,
        sample_ratio=sample_ratio,
        seed=seed,
    )

    try:
        template_l, template_r = get_prompt_template(data_name, prompt_type="edge")
    except Exception:
        template_l = (
            "Question: Based on the two node texts below, decide whether the two nodes "
            "should be connected in the graph. "
        )
        template_r = "Only output True or False."

    tokenizer, model = load_causal_lm(llm_model_path, device=device)
    candidate_list = list(candidates.items())
    prompts = []
    for (u, v), _action_type in candidate_list:
        prompts.append(
            format_binary_edge_prompt(
                template_l,
                template_r,
                _safe_text(texts[u], max_chars=1000),
                _safe_text(texts[v], max_chars=1000),
            )
        )

    responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=edge_max_new_tokens,
        progress_desc="GAugLLM Edge Actions",
    )

    actions = []
    for ((u, v), action_type), response in zip(candidate_list, responses):
        decision = parse_binary_connection_decision(response)
        if action_type == "add" and decision:
            actions.append([u, v, 1])
        elif action_type == "del" and not decision:
            actions.append([u, v, -1])

    save_path = get_gaugllm_edge_actions_path(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=True,
    )
    save_gaugllm_edge_actions(save_path, actions)
    write_artifact_metadata(
        save_path,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.gaugllm_prep",
        extra={
            "method": "GAugLLM",
            "llm_model_path": llm_model_path,
            "k_candidates": k_candidates,
            "sample_ratio": sample_ratio,
            "seed": seed,
            "num_candidates": len(candidate_list),
            "num_actions": len(actions),
        },
    )
    return save_path


def prepare_gaugllm_experts(data_name,
                            data_root=str(DEFAULT_DATA_ROOT),
                            data_type="normal",
                            node_ratio=None,
                            edge_ratio=None,
                            modify_ratio=None,
                            llm_model_path=None,
                            embedding_model_path=None,
                            batch_size=4,
                            expert_max_new_tokens=160,
                            max_node_chars=1500,
                            max_neighbor_chars=1200,
                            max_neighbors=10,
                            device="cuda",
                            embedding_batch_size=256):
    run_prompt_experts(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        llm_model_path=llm_model_path,
        batch_size=batch_size,
        expert_max_new_tokens=expert_max_new_tokens,
        max_node_chars=max_node_chars,
        max_neighbor_chars=max_neighbor_chars,
        max_neighbors=max_neighbors,
        device=device,
    )
    return run_expert_embedding(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        embedding_model_path=embedding_model_path,
        device=device,
        batch_size=embedding_batch_size,
    )


def prepare_gaugllm_artifacts(data_name,
                              data_root=str(DEFAULT_DATA_ROOT),
                              data_type="normal",
                              node_ratio=None,
                              edge_ratio=None,
                              modify_ratio=None,
                              llm_model_path=None,
                              embedding_model_path=None,
                              batch_size=4,
                              expert_max_new_tokens=160,
                              max_node_chars=1500,
                              max_neighbor_chars=1200,
                              max_neighbors=10,
                              device="cuda",
                              embedding_batch_size=256,
                              edge_batch_size=16,
                              edge_max_new_tokens=12,
                              k_candidates=10,
                              sample_ratio=0.5,
                              seed=0):
    prepare_gaugllm_experts(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        llm_model_path=llm_model_path,
        embedding_model_path=embedding_model_path,
        batch_size=batch_size,
        expert_max_new_tokens=expert_max_new_tokens,
        max_node_chars=max_node_chars,
        max_neighbor_chars=max_neighbor_chars,
        max_neighbors=max_neighbors,
        device=device,
        embedding_batch_size=embedding_batch_size,
    )
    return run_edge_actions(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        llm_model_path=llm_model_path,
        device=device,
        batch_size=edge_batch_size,
        edge_max_new_tokens=edge_max_new_tokens,
        k_candidates=k_candidates,
        sample_ratio=sample_ratio,
        seed=seed,
    )


def run_gaugllm_prep(*args, **kwargs):
    return prepare_gaugllm_artifacts(*args, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GAugLLM preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=0.2)
    parser.add_argument("--edge_ratio", type=float, default=0.4)
    parser.add_argument("--modify_ratio", type=float, default=0.8)
    parser.add_argument(
        "--mode",
        choices=["prompt_texts", "embed_texts", "edge_actions", "prepare"],
        default="prepare",
        help="Which GAugLLM preprocessing stage to run",
    )
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    parser.add_argument("--batch_size", type=int, default=4, help="LLM inference batch size")
    parser.add_argument("--embedding_batch_size", type=int, default=256, help="Embedding batch size")
    parser.add_argument("--edge_batch_size", type=int, default=16, help="Edge-action LLM batch size")
    parser.add_argument("--expert_max_new_tokens", type=int, default=160, help="Max new tokens for expert text generation")
    parser.add_argument("--edge_max_new_tokens", type=int, default=12, help="Max new tokens for edge-action decisions")
    add_device_arguments(parser, default_device="cuda", device_help="Embedding / LLM device")
    parser.add_argument("--max_neighbors", type=int, default=10)
    parser.add_argument("--max_node_chars", type=int, default=1500)
    parser.add_argument("--max_neighbor_chars", type=int, default=1200)
    parser.add_argument("--k_candidates", type=int, default=10)
    parser.add_argument("--sample_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.device = resolve_device_spec(args.device, args.gpu_id)
    common_kwargs = {
        "data_name": args.data,
        "data_root": args.data_root,
        "data_type": args.data_type,
        "node_ratio": args.node_ratio,
        "edge_ratio": args.edge_ratio,
        "modify_ratio": args.modify_ratio,
    }
    if args.mode == "prompt_texts":
        run_prompt_experts(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            device=args.device,
            batch_size=args.batch_size,
            expert_max_new_tokens=args.expert_max_new_tokens,
            max_node_chars=args.max_node_chars,
            max_neighbor_chars=args.max_neighbor_chars,
            max_neighbors=args.max_neighbors,
        )
    elif args.mode == "embed_texts":
        run_expert_embedding(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.embedding_batch_size,
        )
    elif args.mode == "edge_actions":
        run_edge_actions(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            device=args.device,
            batch_size=args.edge_batch_size,
            edge_max_new_tokens=args.edge_max_new_tokens,
            k_candidates=args.k_candidates,
            sample_ratio=args.sample_ratio,
            seed=args.seed,
        )
    else:
        prepare_gaugllm_artifacts(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            embedding_model_path=args.embedding_model_path,
            batch_size=args.batch_size,
            expert_max_new_tokens=args.expert_max_new_tokens,
            max_node_chars=args.max_node_chars,
            max_neighbor_chars=args.max_neighbor_chars,
            max_neighbors=args.max_neighbors,
            device=args.device,
            embedding_batch_size=args.embedding_batch_size,
            edge_batch_size=args.edge_batch_size,
            edge_max_new_tokens=args.edge_max_new_tokens,
            k_candidates=args.k_candidates,
            sample_ratio=args.sample_ratio,
            seed=args.seed,
        )
