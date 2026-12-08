import argparse
import os
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from textprocess.common.common_text import (
    generate_chat_responses,
    load_causal_lm,
    load_dataset_for_scenario,
    normalize_scenario_args,
    save_array_artifact,
)
from textprocess.common.embedding_utils import encode_texts
from textprocess.common.model_paths import get_default_llama_path, get_default_sbert_path
from utils.path import DEFAULT_DATA_ROOT
from utils.artifacts import resolve_artifact_path
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_LLAMA_PATH = get_default_llama_path()
DEFAULT_SBERT_PATH = get_default_sbert_path()
PODA_PROMPT_TEMPLATE = (
    "You are performing prompt-based data augmentation for a text-attributed graph. "
    "Rewrite the following node text into a fluent, label-preserving, semantically faithful variant. "
    "Keep the core topic unchanged, remove obvious corruption when present, and make the description slightly more explicit and informative. "
    "Output only the rewritten text.\n\n"
    "Node text:\n{}"
)


def _normalize_generated_texts(original_texts, generated_texts, min_chars=12):
    normalized = []
    fallback_count = 0
    for original, generated in zip(original_texts, generated_texts):
        text = str(generated).strip()
        if len(text) < min_chars:
            text = str(original)
            fallback_count += 1
        normalized.append(text)
    return normalized, fallback_count


def _changed_indices(base_texts, scenario_texts):
    changed = []
    for idx, (base_text, scenario_text) in enumerate(zip(base_texts, scenario_texts)):
        if str(base_text) != str(scenario_text):
            changed.append(idx)
    return changed


def run_generate_text(data_name,
                      data_root=str(DEFAULT_DATA_ROOT),
                      data_type="normal",
                      node_ratio=None,
                      edge_ratio=None,
                      modify_ratio=None,
                      llm_model_path=None,
                      device=None,
                      batch_size=4,
                      max_input_chars=1500,
                      max_new_tokens=160):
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

    if data_type == "normal":
        changed_indices = list(range(len(texts)))
    else:
        base_dataset = load_dataset_for_scenario(
            data_name=data_name,
            data_root=data_root,
            data_type="normal",
            node_ratio=node_ratio,
            edge_ratio=edge_ratio,
            modify_ratio=modify_ratio,
        )
        changed_indices = _changed_indices(base_dataset.texts, texts)

    generated_full = [str(text) for text in texts]
    fallback_count = 0

    if changed_indices:
        tokenizer, model = load_causal_lm(llm_model_path, device=device)
        source_texts = [texts[idx] for idx in changed_indices]
        prompts = [PODA_PROMPT_TEMPLATE.format(str(text)[:max_input_chars]) for text in source_texts]
        generated_texts = generate_chat_responses(
            tokenizer=tokenizer,
            model=model,
            prompts=prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            progress_desc="PoDA text generation",
        )
        normalized_texts, fallback_count = _normalize_generated_texts(source_texts, generated_texts)
        for idx, text in zip(changed_indices, normalized_texts):
            generated_full[idx] = text

    return save_array_artifact(
        array=np.array(generated_full, dtype=object),
        filename="poda_x_text_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.poda_prep",
        extra={
            "method": "PoDA",
            "llm_model_path": llm_model_path,
            "llm_batch_size": int(batch_size),
            "max_input_chars": int(max_input_chars),
            "max_new_tokens": int(max_new_tokens),
            "generated_nodes": int(len(changed_indices)),
            "fallback_count": int(fallback_count),
        },
    )


def run_embed_generated(data_name,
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

    generated_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="poda_x_text_generated.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(generated_text_path):
        raise FileNotFoundError(
            f"Missing generated text artifact: {generated_text_path}. Please run --mode generate_text first."
        )

    generated_texts = np.load(generated_text_path, allow_pickle=True)
    embeddings = encode_texts(
        texts=generated_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    return save_array_artifact(
        array=embeddings,
        filename="poda_x_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.poda_prep",
        extra={
            "method": "PoDA",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "poda_x_text_generated.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_poda_artifacts(data_name,
                           data_root=str(DEFAULT_DATA_ROOT),
                           data_type="normal",
                           node_ratio=None,
                           edge_ratio=None,
                           modify_ratio=None,
                           llm_model_path=None,
                           embedding_model_path=None,
                           device="cuda",
                           llm_batch_size=4,
                           embedding_batch_size=256,
                           max_input_chars=1500,
                           max_new_tokens=160):
    run_generate_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        llm_model_path=llm_model_path,
        device=device,
        batch_size=llm_batch_size,
        max_input_chars=max_input_chars,
        max_new_tokens=max_new_tokens,
    )
    return run_embed_generated(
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


def build_arg_parser():
    parser = argparse.ArgumentParser(description="PoDA preprocessing entry point")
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
        help="Which PoDA preprocessing stage to run",
    )
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(parser, default_device="cuda", device_help="Embedding / LLM device")
    parser.add_argument("--llm_batch_size", type=int, default=4)
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--max_input_chars", type=int, default=1500)
    parser.add_argument("--max_new_tokens", type=int, default=160)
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
        run_generate_text(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            device=args.device,
            batch_size=args.llm_batch_size,
            max_input_chars=args.max_input_chars,
            max_new_tokens=args.max_new_tokens,
        )
    elif args.mode == "embed_generated":
        run_embed_generated(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.embedding_batch_size,
        )
    else:
        prepare_poda_artifacts(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            llm_batch_size=args.llm_batch_size,
            embedding_batch_size=args.embedding_batch_size,
            max_input_chars=args.max_input_chars,
            max_new_tokens=args.max_new_tokens,
        )
