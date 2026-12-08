import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import entropy
from sklearn.cluster import KMeans

# Allow "debug current file" execution from IDE without requiring PYTHONPATH setup.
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
)
from textprocess.common.model_paths import get_default_llama_path
from utils.path import DEFAULT_DATA_ROOT
from utils.artifacts import get_artifact_path, write_artifact_metadata
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_LLAMA_PATH = get_default_llama_path()


def select_active_nodes(features, num_classes, budget=1000):
    print(f"Performing K-Means clustering (K={num_classes}) for node selection...")
    kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init="auto")
    cluster_labels = kmeans.fit_predict(features)
    centers = kmeans.cluster_centers_

    distances = np.zeros(features.shape[0])
    for i in range(features.shape[0]):
        distances[i] = np.linalg.norm(features[i] - centers[cluster_labels[i]])

    sorted_indices = np.argsort(distances)
    selected_nodes = sorted_indices[:budget]

    print(f"Selected {len(selected_nodes)} nodes for LLM annotation.")
    return selected_nodes


def construct_prompt(text, class_names):
    categories_str = ", ".join(class_names)
    return f"""Task: You are an expert paper classifier.
There are following categories: [{categories_str}]

Please read the following paper text:
Text: {text}

What is the category of this paper?
Provide your best guess and a confidence number (0 to 100) that it is correct.
You MUST output ONLY a valid JSON format like this: {{"Answer": "category_name", "Confidence": 95}}
"""


def parse_llm_output(output_text, class_names):
    try:
        import re

        json_str = re.search(r"\{.*\}", output_text, re.DOTALL)
        if json_str:
            data = json.loads(json_str.group(0))
            ans = data.get("Answer", "").strip()
            conf = int(data.get("Confidence", 0))

            for i, class_name in enumerate(class_names):
                if ans.lower() == class_name.lower():
                    return i, conf
    except Exception:
        pass
    return -1, 0


def post_selection(annotated_data, num_classes, conf_threshold=80):
    print("Performing Post-Selection...")
    valid_data = {
        node_id: info
        for node_id, info in annotated_data.items()
        if info["conf"] >= conf_threshold and info["label"] != -1
    }

    if not valid_data:
        print("Warning: All LLM annotations were filtered out by confidence threshold!")
        return {}

    labels = [info["label"] for info in valid_data.values()]
    counts = np.bincount(labels, minlength=num_classes)
    probs = counts / np.sum(counts)
    _current_entropy = entropy(probs + 1e-9)

    final_selected = {}
    for node_id, info in valid_data.items():
        final_selected[node_id] = info["label"]

    print(f"Retained {len(final_selected)} highly confident and diverse annotations.")
    return final_selected


def run_label_rectification(data_name,
                            data_root=str(DEFAULT_DATA_ROOT),
                            data_type="normal",
                            budget=500,
                            node_ratio=None,
                            edge_ratio=None,
                            modify_ratio=None,
                            llm_model_path=None,
                            device=None,
                            batch_size=2):
    print(f"--- Starting LLM-GESN Pipeline for {data_name} ---")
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
    features = dataset.x.numpy()
    texts = dataset.texts
    class_names = dataset.class_name
    num_classes = dataset.num_classes

    selected_nodes = select_active_nodes(features, num_classes, budget=budget)

    print(f"Loading Llama-3 from {llm_model_path}...")
    tokenizer, model = load_causal_lm(llm_model_path, device=device)

    prompts = [construct_prompt(texts[node_id][:2000], class_names) for node_id in selected_nodes]
    print("Start LLM Confidence-Aware Annotation...")
    responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=50,
        progress_desc="Annotating Nodes",
    )

    annotated_data = {}
    for node_id, response in zip(selected_nodes, responses):
        label_idx, conf = parse_llm_output(response, class_names)
        annotated_data[int(node_id)] = {"label": label_idx, "conf": conf}

    final_rectified_labels = post_selection(
        annotated_data,
        num_classes,
        conf_threshold=80,
    )

    save_path = get_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename="llm_rectified_labels.pkl",
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=True,
    )

    with open(save_path, "wb") as handle:
        pickle.dump(final_rectified_labels, handle)
    write_artifact_metadata(
        save_path,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.llm_label_prep",
        extra={
            "budget": budget,
            "llm_model_path": llm_model_path,
            "method": "LLM_GCN",
        },
    )

    print(f"Success! Saved {len(final_rectified_labels)} rectified labels to {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM label rectification entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--budget", type=int, default=500, help="Number of nodes to query")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--batch_size", type=int, default=2, help="LLM inference batch size")
    add_device_arguments(parser, default_device="cuda", device_help="LLM device")
    args = parser.parse_args()
    args.device = resolve_device_spec(args.device, args.gpu_id)

    run_label_rectification(
        data_name=args.data,
        data_root=args.data_root,
        data_type=args.data_type,
        budget=args.budget,
        node_ratio=args.node_ratio,
        edge_ratio=args.edge_ratio,
        modify_ratio=args.modify_ratio,
        llm_model_path=args.llm_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )
