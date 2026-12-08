import argparse
import copy
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

# Allow IDE single-file debug without PYTHONPATH setup.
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
from textprocess.common.model_paths import (
    get_default_bert_path,
    get_default_sbert_path,
)
from utils.path import DEFAULT_DATA_ROOT
from utils.artifacts import resolve_artifact_path
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_BERT_PATH = get_default_bert_path()
DEFAULT_SBERT_PATH = get_default_sbert_path()
WORD_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CTD_MLM_CONFIG = {
    "max_replacements_per_text": 3,
    "max_length": 256,
    "top_k": 8,
    "min_confidence": 0.12,
    "suspicious": {
        "flag_digit": True,
        "flag_underscore": True,
        "flag_hyphen": True,
        "flag_triple_repeat": True,
        "max_token_length": 16,
        "require_unk": True,
    },
}


def _deep_update(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_scenario_ctd_mlm_config(data_type):
    merged = copy.deepcopy(DEFAULT_CTD_MLM_CONFIG)
    config_path = REPO_ROOT / "config" / "node_classification" / str(data_type) / "base.yml"
    if not config_path.exists():
        return merged

    with open(config_path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    preprocess = raw.get("preprocess", {})
    scenario_cfg = {}
    if isinstance(preprocess, dict) and isinstance(preprocess.get("ctd_mlm"), dict):
        scenario_cfg = preprocess["ctd_mlm"]
    elif isinstance(raw.get("ctd_mlm"), dict):
        scenario_cfg = raw["ctd_mlm"]

    return _deep_update(merged, scenario_cfg)


def _is_suspicious_token(token, tokenizer, rules=None):
    rules = rules or {}
    token_l = token.lower()

    flag_digit = bool(rules.get("flag_digit", True))
    flag_underscore = bool(rules.get("flag_underscore", True))
    flag_hyphen = bool(rules.get("flag_hyphen", True))
    flag_triple_repeat = bool(rules.get("flag_triple_repeat", True))
    max_token_length = int(rules.get("max_token_length", 16))
    require_unk = bool(rules.get("require_unk", True))

    if flag_digit and any(ch.isdigit() for ch in token_l):
        return True
    if flag_underscore and "_" in token_l:
        return True
    if flag_hyphen and "-" in token_l:
        return True
    if flag_triple_repeat and re.search(r"(.)\1\1", token_l):
        return True
    if max_token_length > 0 and len(token_l) >= max_token_length:
        return True

    if require_unk:
        token_ids = tokenizer(token_l, add_special_tokens=False)["input_ids"]
        if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in token_ids:
            return True
    return False


def _predict_replacement(masked_text,
                         original_token,
                         tokenizer,
                         model,
                         device,
                         top_k=8,
                         min_confidence=0.12,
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
        if token.lower() == original_token.lower():
            continue
        if not re.fullmatch(r"[A-Za-z]{3,}", token):
            continue
        if score < min_confidence:
            continue
        return token

    return None


def _clean_single_text(text,
                       tokenizer,
                       model,
                       device,
                       max_replacements_per_text=3,
                       top_k=8,
                       min_confidence=0.12,
                       suspicious_rules=None,
                       max_length=256):
    src = str(text)
    working = src

    candidates = []
    for m in WORD_PATTERN.finditer(src):
        token = m.group(0)
        if _is_suspicious_token(token, tokenizer, suspicious_rules):
            candidates.append(token)

    # Keep order while deduplicating.
    seen = set()
    candidates = [t for t in candidates if not (t.lower() in seen or seen.add(t.lower()))]

    replaced = 0
    for token in candidates:
        if replaced >= max_replacements_per_text:
            break

        masked = re.sub(
            rf"\b{re.escape(token)}\b",
            tokenizer.mask_token,
            working,
            count=1,
            flags=re.IGNORECASE,
        )
        if masked == working:
            continue

        pred = _predict_replacement(
            masked_text=masked,
            original_token=token,
            tokenizer=tokenizer,
            model=model,
            device=device,
            top_k=top_k,
            min_confidence=min_confidence,
            max_length=max_length,
        )
        if pred is None:
            continue

        if token[0].isupper():
            pred = pred.capitalize()

        new_working = re.sub(
            rf"\b{re.escape(token)}\b",
            pred,
            working,
            count=1,
            flags=re.IGNORECASE,
        )
        if new_working != working:
            working = new_working
            replaced += 1

    return working, replaced


def run_clean_text(data_name,
                   data_root=str(DEFAULT_DATA_ROOT),
                   data_type="normal",
                   node_ratio=None,
                   edge_ratio=None,
                   modify_ratio=None,
                   bert_model_path=None,
                   device="cuda",
                   max_replacements_per_text=None,
                   top_k=None,
                   min_confidence=None,
                   suspicious_rules=None,
                   max_samples=None,
                   max_length=None):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )

    scenario_cfg = _load_scenario_ctd_mlm_config(data_type=data_type)
    if suspicious_rules is not None:
        _deep_update(scenario_cfg.setdefault("suspicious", {}), suspicious_rules)

    if max_replacements_per_text is None:
        max_replacements_per_text = int(scenario_cfg.get("max_replacements_per_text", 3))
    if top_k is None:
        top_k = int(scenario_cfg.get("top_k", 8))
    if min_confidence is None:
        min_confidence = float(scenario_cfg.get("min_confidence", 0.12))
    if max_length is None:
        max_length = int(scenario_cfg.get("max_length", 256))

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

    cleaned = texts.copy()
    changed_docs = 0
    replaced_tokens_total = 0

    iterator = range(max_samples)
    for idx in tqdm(iterator, desc="CTD-MLM cleaning"):
        new_text, replaced = _clean_single_text(
            text=texts[idx],
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_replacements_per_text=max_replacements_per_text,
            top_k=top_k,
            min_confidence=min_confidence,
            suspicious_rules=scenario_cfg.get("suspicious", {}),
            max_length=max_length,
        )
        cleaned[idx] = new_text
        replaced_tokens_total += replaced
        if new_text != str(texts[idx]):
            changed_docs += 1

    return save_array_artifact(
        array=np.array(cleaned, dtype=object),
        filename="ctd_mlm_x_text_cleaned.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.ctd_mlm_prep",
        extra={
            "method": "CTD-MLM",
            "bert_model_path": bert_model_path,
            "device": device,
            "max_replacements_per_text": int(max_replacements_per_text),
            "top_k": int(top_k),
            "min_confidence": float(min_confidence),
            "suspicious_rules": scenario_cfg.get("suspicious", {}),
            "max_samples": int(max_samples),
            "changed_docs": int(changed_docs),
            "replaced_tokens_total": int(replaced_tokens_total),
        },
    )


def run_embed_cleaned(data_name,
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

    cleaned_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="ctd_mlm_x_text_cleaned.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not os.path.exists(cleaned_text_path):
        raise FileNotFoundError(
            f"Missing cleaned text artifact: {cleaned_text_path}. "
            "Please run --mode clean_text first."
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
        filename="ctd_mlm_x_cleaned.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.ctd_mlm_prep",
        extra={
            "method": "CTD-MLM",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "ctd_mlm_x_text_cleaned.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_ctd_mlm_artifacts(data_name,
                              data_root=str(DEFAULT_DATA_ROOT),
                              data_type="normal",
                              node_ratio=None,
                              edge_ratio=None,
                              modify_ratio=None,
                              bert_model_path=None,
                              embedding_model_path=None,
                              device="cuda",
                              batch_size=256,
                              max_replacements_per_text=None,
                              top_k=None,
                              min_confidence=None,
                              suspicious_rules=None,
                              max_samples=None,
                              max_length=None):
    run_clean_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        bert_model_path=bert_model_path,
        device=device,
        max_replacements_per_text=max_replacements_per_text,
        top_k=top_k,
        min_confidence=min_confidence,
        suspicious_rules=suspicious_rules,
        max_samples=max_samples,
        max_length=max_length,
    )
    return run_embed_cleaned(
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
    parser = argparse.ArgumentParser(description="CTD-MLM preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=["clean_text", "embed_cleaned", "prepare"],
        default="prepare",
        help="Which CTD-MLM preprocessing stage to run",
    )
    parser.add_argument("--bert_model_path", default=None, help="Override BERT MLM path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(
        parser,
        default_device="cuda" if torch.cuda.is_available() else "cpu",
        device_help="Embedding / BERT device",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_replacements_per_text", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_confidence", type=float, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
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
        run_clean_text(
            **common_kwargs,
            bert_model_path=args.bert_model_path,
            device=args.device,
            max_replacements_per_text=args.max_replacements_per_text,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_samples=args.max_samples,
            max_length=args.max_length,
        )
    elif args.mode == "embed_cleaned":
        run_embed_cleaned(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        prepare_ctd_mlm_artifacts(
            **common_kwargs,
            bert_model_path=args.bert_model_path,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_replacements_per_text=args.max_replacements_per_text,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_samples=args.max_samples,
            max_length=args.max_length,
        )
