import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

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
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_scenario_ngram_config(data_type):
    config_path = REPO_ROOT / "config" / "node_classification" / str(data_type) / "base.yml"
    if not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    preprocess = raw.get("preprocess", {})
    if isinstance(preprocess, dict) and isinstance(preprocess.get("ngram_complete"), dict):
        return preprocess["ngram_complete"]
    return {}


def build_ngram_model(texts, n=2):
    """Build N-gram model from texts."""
    model = defaultdict(lambda: defaultdict(int))
    for text in texts:
        tokens = str(text).split()
        for i in range(len(tokens) - n + 1):
            prefix = tuple(tokens[i:i+n-1])
            suffix = tokens[i+n-1]
            model[prefix][suffix] += 1
    return model


def complete_text(text, model, n=2):
    """Complete text using N-gram model."""
    tokens = str(text).split()
    if len(tokens) < n-1:
        return text

    prefix = tuple(tokens[-(n-1):])
    if prefix in model:
        next_word = max(model[prefix].items(), key=lambda x: x[1])[0]
        return text + " " + next_word
    return text


def run_complete_text(data_name,
                     data_root=str(DEFAULT_DATA_ROOT),
                     data_type="normal",
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     n=2,
                     max_samples=None):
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
    texts = list(dataset.texts)

    if max_samples is not None:
        max_samples = int(max_samples)
        max_samples = max(0, min(max_samples, len(texts)))
    else:
        max_samples = len(texts)

    model = build_ngram_model(texts[:max_samples], n=n)

    completed = []
    for idx in tqdm(range(max_samples), desc="N-gram completion"):
        completed_text = complete_text(texts[idx], model, n=n)
        completed.append(completed_text)

    return save_array_artifact(
        array=np.array(completed, dtype=object),
        filename="ngram_complete_x_text_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.ngram_complete_prep",
        extra={
            "method": "NgramComplete",
            "n": int(n),
            "max_samples": int(max_samples),
        },
    )


def run_embed_completed(data_name,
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

    completed_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="ngram_complete_x_text_generated.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(completed_text_path):
        raise FileNotFoundError(
            f"Missing completed text artifact: {completed_text_path}. "
            "Please run --mode complete_text first."
        )

    completed_texts = np.load(completed_text_path, allow_pickle=True)
    embeddings = encode_texts(
        texts=completed_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    return save_array_artifact(
        array=embeddings,
        filename="ngram_complete_x_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.ngram_complete_prep",
        extra={
            "method": "NgramComplete",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "ngram_complete_x_text_generated.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_ngram_complete_artifacts(data_name,
                                   data_root=str(DEFAULT_DATA_ROOT),
                                   data_type="normal",
                                   node_ratio=None,
                                   edge_ratio=None,
                                   modify_ratio=None,
                                   n=2,
                                   embedding_model_path=None,
                                   device="cuda",
                                   batch_size=256,
                                   max_samples=None):
    run_complete_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        n=n,
        max_samples=max_samples,
    )
    return run_embed_completed(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        embedding_model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="NgramComplete preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=["complete_text", "embed_completed", "prepare"],
        default="prepare",
        help="Which NgramComplete preprocessing stage to run",
    )
    parser.add_argument("--n", type=int, default=2, help="N-gram size")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(
        parser,
        default_device="cuda" if torch.cuda.is_available() else "cpu",
        device_help="Embedding device",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None)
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

    if args.mode == "complete_text":
        run_complete_text(
            **common_kwargs,
            n=args.n,
            max_samples=args.max_samples,
        )
    elif args.mode == "embed_completed":
        run_embed_completed(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        prepare_ngram_complete_artifacts(
            **common_kwargs,
            n=args.n,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
