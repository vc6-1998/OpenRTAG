import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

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


def _load_scenario_regex_config(data_type):
    config_path = REPO_ROOT / "config" / "node_classification" / str(data_type) / "base.yml"
    if not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    preprocess = raw.get("preprocess", {})
    if isinstance(preprocess, dict) and isinstance(preprocess.get("regex_denoise"), dict):
        return preprocess["regex_denoise"]
    return {}


def run_denoise_text(data_name,
                     data_root=str(DEFAULT_DATA_ROOT),
                     data_type="normal",
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     device="cuda",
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

    def clean_single_text(text):
        src = str(text)
        src = re.sub(r'<[^>]+>', '', src)
        src = re.sub(r'http\S+', '', src)
        src = re.sub(r'[^a-zA-Z0-9\s]', '', src)
        src = re.sub(r'\s+', ' ', src).strip()
        return src

    denoised = [clean_single_text(texts[idx]) for idx in range(max_samples)]

    return save_array_artifact(
        array=np.array(denoised, dtype=object),
        filename="regex_denoise_x_text_cleaned.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.regex_denoise_prep",
        extra={
            "method": "RegexDenoise",
            "device": device,
            "max_samples": int(max_samples),
        },
    )


def run_embed_denoised(data_name,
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

    denoised_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="regex_denoise_x_text_cleaned.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(denoised_text_path):
        raise FileNotFoundError(
            f"Missing denoised text artifact: {denoised_text_path}. "
            "Please run --mode denoise_text first."
        )

    denoised_texts = np.load(denoised_text_path, allow_pickle=True)
    embeddings = encode_texts(
        texts=denoised_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    return save_array_artifact(
        array=embeddings,
        filename="regex_denoise_x_cleaned.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.regex_denoise_prep",
        extra={
            "method": "RegexDenoise",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "regex_denoise_x_text_cleaned.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_regex_denoise_artifacts(data_name,
                                   data_root=str(DEFAULT_DATA_ROOT),
                                   data_type="normal",
                                   node_ratio=None,
                                   edge_ratio=None,
                                   modify_ratio=None,
                                   embedding_model_path=None,
                                   device="cuda",
                                   batch_size=256,
                                   max_samples=None):
    run_denoise_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        device=device,
        max_samples=max_samples,
    )
    return run_embed_denoised(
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
    parser = argparse.ArgumentParser(description="RegexDenoise preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=["denoise_text", "embed_denoised", "prepare"],
        default="prepare",
        help="Which RegexDenoise preprocessing stage to run",
    )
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

    if args.mode == "denoise_text":
        run_denoise_text(
            **common_kwargs,
            device=args.device,
            max_samples=args.max_samples,
        )
    elif args.mode == "embed_denoised":
        run_embed_denoised(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        prepare_regex_denoise_artifacts(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
