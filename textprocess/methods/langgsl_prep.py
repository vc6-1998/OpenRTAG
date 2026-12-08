import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Allow "debug current file" execution from IDE without requiring PYTHONPATH setup.
if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from dataprocess.feature_paths import resolve_processed_feature_path
from textprocess.common.common_text import (
    normalize_scenario_args,
    run_cleaning as run_common_cleaning,
    save_array_artifact,
)
from textprocess.common.embedding_utils import encode_texts
from textprocess.common.model_paths import (
    get_default_llama_path,
    get_default_sbert_path,
)
from utils.path import DEFAULT_DATA_ROOT
from utils.artifacts import resolve_artifact_path
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_LLAMA_PATH = get_default_llama_path()
DEFAULT_SBERT_PATH = get_default_sbert_path()
LANGGSL_CLEANING_PROMPT = (
    "Please extract the key entities and topic from the following paper text. "
    "Keep it concise and informative for classification.\n\nText: {}"
)


def run_cleaning(data_name,
                 data_root=str(DEFAULT_DATA_ROOT),
                 data_type="normal",
                 node_ratio=None,
                 edge_ratio=None,
                 modify_ratio=None,
                 llm_model_path=None,
                 device=None,
                 batch_size=4,
                 max_input_chars=1500,
                 max_new_tokens=100):
    llm_model_path = llm_model_path or DEFAULT_LLAMA_PATH
    return run_common_cleaning(
        data_name=data_name,
        llm_model_path=llm_model_path,
        prompt_template=LANGGSL_CLEANING_PROMPT,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        device=device,
        batch_size=batch_size,
        max_input_chars=max_input_chars,
        max_new_tokens=max_new_tokens,
        output_filename="x_text_cleaned.npy",
        producer="methods.langgsl_prep",
        extra={"method": "LangGSL"},
    )


def run_raw_embedding(data_name,
                      data_root=str(DEFAULT_DATA_ROOT),
                      data_type="normal",
                      node_ratio=None,
                      edge_ratio=None,
                      modify_ratio=None,
                      embedding_model_path=None):
    del embedding_model_path
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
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
    return feature_path


def run_cleaned_embedding(data_name,
                          data_root=str(DEFAULT_DATA_ROOT),
                          data_type="normal",
                          node_ratio=None,
                          edge_ratio=None,
                          modify_ratio=None,
                          embedding_model_path=None,
                          device="cuda",
                          batch_size=256):
    embedding_model_path = embedding_model_path or DEFAULT_SBERT_PATH
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )

    cleaned_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="x_text_cleaned.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(cleaned_text_path):
        raise FileNotFoundError(
            f"Missing cleaned text artifact: {cleaned_text_path}. "
            "Please run clean_text mode first."
        )

    cleaned_texts = np.load(cleaned_text_path, allow_pickle=True)
    embeddings = encode_texts(
        texts=cleaned_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    return save_array_artifact(
        array=embeddings,
        filename="x_cleaned.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.langgsl_prep",
        extra={
            "method": "LangGSL",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "x_text_cleaned.npy",
        },
    )


def prepare_langgsl_artifacts(data_name,
                              data_root=str(DEFAULT_DATA_ROOT),
                              data_type="normal",
                              node_ratio=None,
                              edge_ratio=None,
                              modify_ratio=None,
                              clean=True,
                              llm_model_path=None,
                              embedding_model_path=None,
                              device="cuda",
                              batch_size=256,
                              clean_batch_size=4,
                              clean_max_input_chars=1500,
                              clean_max_new_tokens=100):
    if clean:
        run_cleaning(
            data_name=data_name,
            data_root=data_root,
            data_type=data_type,
            node_ratio=node_ratio,
            edge_ratio=edge_ratio,
            modify_ratio=modify_ratio,
            llm_model_path=llm_model_path,
            batch_size=clean_batch_size,
            max_input_chars=clean_max_input_chars,
            max_new_tokens=clean_max_new_tokens,
        )
        return run_cleaned_embedding(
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

    return run_raw_embedding(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        embedding_model_path=embedding_model_path,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="LangGSL preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=["clean_text", "embed_raw", "embed_cleaned", "prepare"],
        default="prepare",
        help="Which LangGSL preprocessing stage to run",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="When mode=prepare, run cleaned-text pipeline instead of raw feature use",
    )
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(parser, default_device="cuda", device_help="Embedding / LLM device")
    parser.add_argument("--batch_size", type=int, default=256, help="Embedding batch size for cleaned mode")
    parser.add_argument("--clean_batch_size", type=int, default=4, help="LLM cleaning batch size")
    parser.add_argument("--clean_max_input_chars", type=int, default=1500, help="Max chars from original text used in cleaning prompt")
    parser.add_argument("--clean_max_new_tokens", type=int, default=100, help="Max new tokens for cleaned text generation")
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
    if args.mode == "clean_text":
        run_cleaning(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            device=args.device,
            batch_size=args.clean_batch_size,
            max_input_chars=args.clean_max_input_chars,
            max_new_tokens=args.clean_max_new_tokens,
        )
    elif args.mode == "embed_raw":
        path = run_raw_embedding(**common_kwargs, embedding_model_path=args.embedding_model_path)
        print(path)
    elif args.mode == "embed_cleaned":
        run_cleaned_embedding(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        prepare_langgsl_artifacts(
            **common_kwargs,
            clean=args.clean,
            llm_model_path=args.llm_model_path,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
            clean_batch_size=args.clean_batch_size,
            clean_max_input_chars=args.clean_max_input_chars,
            clean_max_new_tokens=args.clean_max_new_tokens,
        )
