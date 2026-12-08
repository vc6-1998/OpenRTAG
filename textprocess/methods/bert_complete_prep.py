import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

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
from textprocess.common.model_paths import get_default_bert_path, get_default_sbert_path
from utils.artifacts import resolve_artifact_path
from utils.path import DEFAULT_DATA_ROOT
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_BERT_PATH = get_default_bert_path()
DEFAULT_SBERT_PATH = get_default_sbert_path()
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_scenario_bert_config(data_type):
    config_path = REPO_ROOT / "config" / "node_classification" / str(data_type) / "base.yml"
    if not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    preprocess = raw.get("preprocess", {})
    if isinstance(preprocess, dict) and isinstance(preprocess.get("bert_complete"), dict):
        return preprocess["bert_complete"]
    return {}


def _predict_completion(masked_text,
                       tokenizer,
                       model,
                       device,
                       top_k=8,
                       max_length=256):
    inputs = tokenizer(
        masked_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    mask_pos = (inputs["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=False)
    if mask_pos.numel() == 0:
        return None

    with torch.no_grad():
        logits = model(**inputs).logits

    pos = mask_pos[0, 1].item()
    probs = torch.softmax(logits[0, pos], dim=-1)
    top_k = max(1, int(top_k))
    top_scores, top_ids = torch.topk(probs, k=top_k)

    for score, token_id in zip(top_scores.tolist(), top_ids.tolist()):
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token.startswith("##"):
            continue
        if not re.fullmatch(r"[A-Za-z]{3,}", token):
            continue
        return token

    return None


def _complete_single_text(text,
                        tokenizer,
                        model,
                        device,
                        max_completions_per_text=3,
                        top_k=8,
                        max_length=256):
    src = str(text)
    tokens = src.split()

    if len(tokens) < 3:
        return src, 0

    mask_pos = len(tokens) // 2

    masked = " ".join(tokens[:mask_pos] + [tokenizer.mask_token] + tokens[mask_pos+1:])
    if masked == src:
        return src, 0

    pred = _predict_completion(
        masked_text=masked,
        tokenizer=tokenizer,
        model=model,
        device=device,
        top_k=top_k,
        max_length=max_length,
    )
    if pred is None:
        return src, 0

    if tokens[mask_pos][0].isupper():
        pred = pred.capitalize()

    new_tokens = tokens[:mask_pos] + [pred] + tokens[mask_pos+1:]
    new_text = " ".join(new_tokens)

    return new_text, 1


def run_complete_text(data_name,
                     data_root=str(DEFAULT_DATA_ROOT),
                     data_type="normal",
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     bert_model_path=None,
                     device="cuda",
                     max_completions_per_text=3,
                     top_k=8,
                     max_samples=None,
                     max_length=256):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )

    bert_model_path = bert_model_path or DEFAULT_BERT_PATH
    if not os.path.exists(bert_model_path):
        raise FileNotFoundError(
            f"Missing BERT model path: {bert_model_path}. "
            "Please set OPENRTAG_BERT_PATH or place bert-base-uncased under OPENRTAG_HF_ROOT."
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

    tokenizer = AutoTokenizer.from_pretrained(bert_model_path)
    model = AutoModelForMaskedLM.from_pretrained(bert_model_path).to(device).eval()

    completed = texts.copy()
    changed_docs = 0
    completed_tokens_total = 0

    iterator = range(max_samples)
    for idx in tqdm(iterator, desc="BERT completion"):
        new_text, completed_count = _complete_single_text(
            text=texts[idx],
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_completions_per_text=max_completions_per_text,
            top_k=top_k,
            max_length=max_length,
        )
        completed[idx] = new_text
        completed_tokens_total += completed_count
        if new_text != str(texts[idx]):
            changed_docs += 1

    return save_array_artifact(
        array=np.array(completed, dtype=object),
        filename="bert_complete_x_text_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.bert_complete_prep",
        extra={
            "method": "BERT-Complete",
            "bert_model_path": bert_model_path,
            "device": device,
            "max_completions_per_text": int(max_completions_per_text),
            "top_k": int(top_k),
            "max_samples": int(max_samples),
            "changed_docs": int(changed_docs),
            "completed_tokens_total": int(completed_tokens_total),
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
        filename="bert_complete_x_text_generated.npy",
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
        filename="bert_complete_x_generated.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.bert_complete_prep",
        extra={
            "method": "BERT-Complete",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "bert_complete_x_text_generated.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_bert_complete_artifacts(data_name,
                                   data_root=str(DEFAULT_DATA_ROOT),
                                   data_type="normal",
                                   node_ratio=None,
                                   edge_ratio=None,
                                   modify_ratio=None,
                                   bert_model_path=None,
                                   embedding_model_path=None,
                                   device="cuda",
                                   batch_size=256,
                                   max_completions_per_text=3,
                                   top_k=8,
                                   max_samples=None,
                                   max_length=256):
    run_complete_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        bert_model_path=bert_model_path,
        device=device,
        max_completions_per_text=max_completions_per_text,
        top_k=top_k,
        max_samples=max_samples,
        max_length=max_length,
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
    parser = argparse.ArgumentParser(description="BERT-Complete preprocessing entry point")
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
        help="Which BERT-Complete preprocessing stage to run",
    )
    parser.add_argument("--bert_model_path", default=None, help="Override BERT MLM path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(
        parser,
        default_device="cuda" if torch.cuda.is_available() else "cpu",
        device_help="Embedding / BERT device",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_completions_per_text", type=int, default=3)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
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
            bert_model_path=args.bert_model_path,
            device=args.device,
            max_completions_per_text=args.max_completions_per_text,
            top_k=args.top_k,
            max_samples=args.max_samples,
            max_length=args.max_length,
        )
    elif args.mode == "embed_completed":
        run_embed_completed(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        prepare_bert_complete_artifacts(
            **common_kwargs,
            bert_model_path=args.bert_model_path,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_completions_per_text=args.max_completions_per_text,
            top_k=args.top_k,
            max_samples=args.max_samples,
            max_length=args.max_length,
        )
