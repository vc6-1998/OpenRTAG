import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch

if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parent
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from dataprocess.feature_paths import get_processed_base_feature_path
from dataprocess.raw_text import load_raw_texts
from textprocess.common.embedding_utils import load_embedding_model, encode_texts
from utils.path import DEFAULT_DATA_ROOT, resolve_data_root


TEXT_PROBABILITIES = ("noise", "sparsity", "imbalance")


def _load_texts(path):
    return np.load(path, allow_pickle=True)


def _encode_and_save(texts,
                     save_path,
                     model,
                     batch_size,
                     overwrite=False,
                     show_progress_bar=True):
    if os.path.exists(save_path) and not overwrite:
        print(f"[skip] Exists: {save_path}")
        return save_path

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    features = encode_texts(
        texts=texts,
        model=model,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )
    np.save(save_path, features)
    print(f"[save] {save_path} shape={features.shape}")
    return save_path


def _build_base_features(data_root,
                         data_name,
                         model,
                         batch_size,
                         overwrite=False,
                         show_progress_bar=True):
    dst_feature_path = get_processed_base_feature_path(data_root=data_root, data_name=data_name)
    texts = load_raw_texts(os.path.join(data_root, data_name, "raw"), allow_pickle=True)
    return _encode_and_save(
        texts=texts,
        save_path=dst_feature_path,
        model=model,
        batch_size=batch_size,
        overwrite=overwrite,
        show_progress_bar=show_progress_bar,
    )


def _iter_text_source_files(data_root, data_name):
    for prob in TEXT_PROBABILITIES:
        text_dir = os.path.join(data_root, data_name, "processed", prob, "text")
        if not os.path.isdir(text_dir):
            continue
        pattern = os.path.join(text_dir, "x_text_*.npy")
        for src_path in sorted(glob.glob(pattern)):
            filename = os.path.basename(src_path)
            dst_filename = filename.replace("x_text_", "x_", 1)
            dst_path = os.path.join(text_dir, dst_filename)
            yield src_path, dst_path


def _build_text_scenario_features(data_root,
                                  data_name,
                                  model,
                                  batch_size,
                                  overwrite=False,
                                  show_progress_bar=True):
    built = []
    for src_path, dst_path in _iter_text_source_files(data_root=data_root, data_name=data_name):
        texts = _load_texts(src_path)
        built.append(
            _encode_and_save(
                texts=texts,
                save_path=dst_path,
                model=model,
                batch_size=batch_size,
                overwrite=overwrite,
                show_progress_bar=show_progress_bar,
            )
        )
    if not built:
        print(f"[warn] No text scenario source files found under {data_root}/{data_name}/processed/*/text/x_text_*.npy")
    return built


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build semantic embedding features into datasets/*/processed without using load_data.",
    )
    parser.add_argument("--data", nargs="+", required=True, help="Dataset names, e.g. cora citeseer")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--model_path", default=None, help="SentenceTransformer model path")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Embedding device",
    )
    parser.add_argument("--batch_size", type=int, default=256, help="Embedding batch size")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument(
        "--skip_text_scenarios",
        action="store_true",
        help="Only build processed/x.npy and skip processed/*/text/x_*.npy",
    )
    parser.add_argument(
        "--skip_base",
        action="store_true",
        help="Skip processed/x.npy and only build processed/*/text/x_*.npy",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.data_root = str(resolve_data_root(args.data_root))
    model, resolved_model_path = load_embedding_model(model_path=args.model_path, device=args.device)
    print(f"[model] Loaded embedding model from: {resolved_model_path}")

    for data_name in args.data:
        print(f"\n=== Building embeddings for {data_name} ===")
        if not args.skip_base:
            _build_base_features(
                data_root=args.data_root,
                data_name=data_name,
                model=model,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
                show_progress_bar=True,
            )
        if not args.skip_text_scenarios:
            _build_text_scenario_features(
                data_root=args.data_root,
                data_name=data_name,
                model=model,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
                show_progress_bar=True,
            )


if __name__ == "__main__":
    main()
