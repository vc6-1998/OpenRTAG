import argparse
import json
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


def _format_class_block(class_names):
    if not class_names:
        return "No fixed label list is provided for this dataset."
    return "\n".join(f"- {name}" for name in class_names)


def _build_tape_prompt(text, class_names, top_k):
    class_block = _format_class_block(class_names)
    return (
        "You are preparing semantic supervision for a text-attributed graph backbone.\n"
        "Read the node text and produce:\n"
        "1. a ranked prediction list of likely categories\n"
        "2. a concise explanation of the reasoning\n\n"
        "Return ONLY valid JSON in the form:\n"
        '{"predictions": ["label1", "label2"], "explanation": "reasoning text"}\n\n'
        f"Use at most {top_k} predictions.\n"
        f"Candidate labels:\n{class_block}\n\n"
        f"Node text:\n{text}"
    )


def _extract_json_block(response):
    text = str(response).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


def _normalize_prediction_list(raw_predictions, class_names, top_k):
    if isinstance(raw_predictions, str):
        items = [item.strip() for item in raw_predictions.split(",") if item.strip()]
    elif isinstance(raw_predictions, list):
        items = [str(item).strip() for item in raw_predictions if str(item).strip()]
    else:
        items = []

    if class_names:
        valid = set(class_names)
        items = [item for item in items if item in valid]

    dedup = []
    seen = set()
    for item in items:
        if item not in seen:
            dedup.append(item)
            seen.add(item)
        if len(dedup) >= top_k:
            break
    return dedup


def _parse_tape_response(response, class_names, top_k):
    parsed = None
    raw = _extract_json_block(response)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = None

    predictions = []
    explanation = ""

    if isinstance(parsed, dict):
        predictions = _normalize_prediction_list(parsed.get("predictions", []), class_names, top_k)
        explanation = str(parsed.get("explanation", "")).strip()

    if not predictions and class_names:
        for label in class_names:
            if label in str(response):
                predictions.append(label)
            if len(predictions) >= top_k:
                break

    if not explanation:
        explanation = str(response).strip()

    if not predictions:
        predictions = ["unknown_prediction"]

    prediction_text = " | ".join(predictions[:top_k])
    return prediction_text, explanation


def run_generate_text(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    llm_model_path=None,
    device=None,
    batch_size=4,
    max_input_chars=1600,
    max_new_tokens=220,
    top_k=5,
):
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

    texts = [str(text)[:max_input_chars] for text in dataset.texts]
    class_names = list(getattr(dataset, "class_name", []))

    tokenizer, model = load_causal_lm(llm_model_path, device=device)
    prompts = [_build_tape_prompt(text, class_names, top_k) for text in texts]
    responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        progress_desc="TAPE prompt generation",
    )

    pred_texts = []
    expl_texts = []
    for response in responses:
        prediction_text, explanation_text = _parse_tape_response(
            response=response,
            class_names=class_names,
            top_k=top_k,
        )
        pred_texts.append(prediction_text)
        expl_texts.append(explanation_text)

    save_array_artifact(
        array=np.array(expl_texts, dtype=object),
        filename="tape_x_text_expl.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.tape_prep",
        extra={
            "method": "TAPE",
            "artifact_role": "explanation_text",
            "llm_model_path": llm_model_path,
            "llm_batch_size": int(batch_size),
            "max_input_chars": int(max_input_chars),
            "max_new_tokens": int(max_new_tokens),
            "top_k": int(top_k),
        },
    )

    return save_array_artifact(
        array=np.array(pred_texts, dtype=object),
        filename="tape_x_text_pred.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.tape_prep",
        extra={
            "method": "TAPE",
            "artifact_role": "prediction_text",
            "llm_model_path": llm_model_path,
            "llm_batch_size": int(batch_size),
            "max_input_chars": int(max_input_chars),
            "max_new_tokens": int(max_new_tokens),
            "top_k": int(top_k),
        },
    )


def run_embed_generated(
    data_name,
    data_root=str(DEFAULT_DATA_ROOT),
    data_type="normal",
    node_ratio=None,
    edge_ratio=None,
    modify_ratio=None,
    embedding_model_path=None,
    device="cuda",
    batch_size=256,
):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    embedding_model_path = embedding_model_path or DEFAULT_SBERT_PATH

    expl_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="tape_x_text_expl.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    pred_text_path = resolve_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="tape_x_text_pred.npy",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    if not Path(expl_text_path).exists() or not Path(pred_text_path).exists():
        raise FileNotFoundError(
            "Missing TAPE text artifacts. "
            f"Expected both {expl_text_path} and {pred_text_path}. "
            "Please run --mode generate_text first."
        )

    expl_texts = np.load(expl_text_path, allow_pickle=True)
    pred_texts = np.load(pred_text_path, allow_pickle=True)

    expl_embeddings = encode_texts(
        texts=expl_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )
    pred_embeddings = encode_texts(
        texts=pred_texts,
        model_path=embedding_model_path,
        device=device,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    save_array_artifact(
        array=expl_embeddings,
        filename="tape_x_expl.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.tape_prep",
        extra={
            "method": "TAPE",
            "artifact_role": "explanation_embedding",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "tape_x_text_expl.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )

    return save_array_artifact(
        array=pred_embeddings,
        filename="tape_x_pred.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.tape_prep",
        extra={
            "method": "TAPE",
            "artifact_role": "prediction_embedding",
            "embedding_model_path": embedding_model_path,
            "source_artifact_filename": "tape_x_text_pred.npy",
            "device": device,
            "batch_size": int(batch_size),
        },
    )


def prepare_tape_artifacts(
    data_name,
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
    max_input_chars=1600,
    max_new_tokens=220,
    top_k=5,
):
    run_generate_text(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        llm_model_path=llm_model_path,
        batch_size=llm_batch_size,
        max_input_chars=max_input_chars,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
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
    parser = argparse.ArgumentParser(description="TAPE preprocessing entry point")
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
        help="Which TAPE preprocessing stage to run",
    )
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--embedding_model_path", default=None, help="Override embedding model path")
    add_device_arguments(parser, default_device="cuda", device_help="Embedding / LLM device")
    parser.add_argument("--llm_batch_size", type=int, default=4)
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--max_input_chars", type=int, default=1600)
    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--top_k", type=int, default=5)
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
            top_k=args.top_k,
        )
    elif args.mode == "embed_generated":
        run_embed_generated(
            **common_kwargs,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            batch_size=args.embedding_batch_size,
        )
    else:
        prepare_tape_artifacts(
            **common_kwargs,
            llm_model_path=args.llm_model_path,
            embedding_model_path=args.embedding_model_path,
            device=args.device,
            llm_batch_size=args.llm_batch_size,
            embedding_batch_size=args.embedding_batch_size,
            max_input_chars=args.max_input_chars,
            max_new_tokens=args.max_new_tokens,
            top_k=args.top_k,
        )
