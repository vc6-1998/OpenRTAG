import argparse

import numpy as np

import sys
from pathlib import Path

# Allow "debug current file" execution from IDE without requiring PYTHONPATH setup.
if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)


from textprocess.common.common_pairwise_llm import (
    collect_undirected_edges,
    format_edge_relevance_prompt,
    parse_relevance_score,
)
from textprocess.common.common_text import (
    generate_chat_responses,
    load_causal_lm,
    load_dataset_for_scenario,
    normalize_scenario_args,
    save_array_artifact,
)
from textprocess.common.model_paths import get_default_llama_path
from utils.path import DEFAULT_DATA_ROOT
from utils.llm.prompt_utils import get_prompt_template
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_LLAMA_PATH = get_default_llama_path()


def run_edge_scoring(data_name,
                     data_type="normal",
                     data_root=str(DEFAULT_DATA_ROOT),
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     llm_model_path=None,
                     device=None,
                     batch_size=16,
                     max_new_tokens=100):
    print(f"=== LLM4RGNN Pre-processing for {data_name} ===")
    llm_model_path = llm_model_path or DEFAULT_LLAMA_PATH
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
    texts = dataset.texts
    edges = collect_undirected_edges(dataset.adj)
    print(f"Total edges to evaluate: {len(edges)}")

    print(f"Loading Llama-3 from {llm_model_path}...")
    tokenizer, model = load_causal_lm(llm_model_path, device=device)

    template = get_prompt_template(data_name, "edge2")
    if isinstance(template, tuple):
        template = template[0]

    prompts = []
    prompt_edges = []
    result_list = []

    for u, v in edges:
        text_u = texts[u][:1000]
        text_v = texts[v][:1000]
        if len(text_u) < 5 or len(text_v) < 5:
            result_list.append({"edge": [u, v], "relevance_score": 3})
            result_list.append({"edge": [v, u], "relevance_score": 3})
            continue

        prompts.append(format_edge_relevance_prompt(template, text_u, text_v))
        prompt_edges.append((u, v))

    print("Starting inference...")
    responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        progress_desc="Scoring Edges",
    )

    for (u, v), response in zip(prompt_edges, responses):
        score = parse_relevance_score(response, default_score=3)
        result_list.append({"edge": [u, v], "relevance_score": score})
        result_list.append({"edge": [v, u], "relevance_score": score})

    save_path = save_array_artifact(
        array=np.array(result_list, dtype=object),
        filename="edge_relevance.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.llm4rgnn_prep",
        extra={"llm_model_path": llm_model_path, "method": "LLM4RGNN"},
    )
    print(f"Saved to {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM4RGNN preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--batch_size", type=int, default=16, help="LLM inference batch size")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Max new tokens for edge scoring generation")
    add_device_arguments(parser, default_device="cuda", device_help="LLM device")
    args = parser.parse_args()
    args.device = resolve_device_spec(args.device, args.gpu_id)

    run_edge_scoring(
        data_name=args.data,
        data_root=args.data_root,
        data_type=args.data_type,
        node_ratio=args.node_ratio,
        edge_ratio=args.edge_ratio,
        modify_ratio=args.modify_ratio,
        llm_model_path=args.llm_model_path,
        device=args.device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
