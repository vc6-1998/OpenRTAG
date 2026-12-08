import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# Allow "debug current file" execution from IDE without requiring PYTHONPATH setup.
if __package__ is None or __package__ == "":
    _repo_root = Path(__file__).resolve().parents[2]
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from backbone.mlp import MLP
from textprocess.common.common_pairwise_llm import (
    format_binary_edge_prompt,
    parse_binary_connection_decision,
)
from textprocess.common.common_text import (
    generate_chat_responses,
    load_causal_lm,
    load_dataset_for_scenario,
    normalize_scenario_args,
    save_array_artifact,
)
from utils.path import DEFAULT_DATA_ROOT
from textprocess.common.model_paths import get_default_llama_path
from utils.llm.prompt_utils import get_prompt_template
from utils.device import add_device_arguments, resolve_device_spec


DEFAULT_LLAMA_PATH = get_default_llama_path()
K_CANDIDATES = 10
SAMPLE_RATIO = 0.5


def train_mlp_predictor(features, adj, device="cuda"):
    print(">>> Training MLP Edge Predictor for Candidate Generation...")
    rows, cols = adj.nonzero()
    mask = rows < cols
    pos_edges = np.stack([rows[mask], cols[mask]], axis=1)

    num_pos = len(pos_edges)
    neg_edges = []
    while len(neg_edges) < num_pos:
        u = random.randint(0, features.shape[0] - 1)
        v = random.randint(0, features.shape[0] - 1)
        if u != v and adj[u, v] == 0:
            neg_edges.append([u, v])
    neg_edges = np.array(neg_edges)

    x_pos = np.concatenate([features[pos_edges[:, 0]], features[pos_edges[:, 1]]], axis=1)
    x_neg = np.concatenate([features[neg_edges[:, 0]], features[neg_edges[:, 1]]], axis=1)

    x = np.concatenate([x_pos, x_neg], axis=0)
    y = np.concatenate([np.ones(num_pos), np.zeros(num_pos)], axis=0)

    x = torch.FloatTensor(x).to(device)
    y = torch.FloatTensor(y).to(device).unsqueeze(1)

    model = MLP(input_dim=x.shape[1], hidden_dim=256, output_dim=1, output_head="sigmoid").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()

    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f"MLP Epoch {epoch}, Loss: {loss.item():.4f}")

    return model


def get_candidates(model, features, adj, k, device="cuda"):
    print(">>> Generating Candidates...")
    model.eval()
    num_nodes = features.shape[0]

    norm_feat = F.normalize(torch.FloatTensor(features).to(device))
    sim_mat = torch.mm(norm_feat, norm_feat.t())

    candidates_to_check = []
    sim_np = sim_mat.cpu().numpy()
    rows, cols = adj.nonzero()
    existing_set = set(zip(rows, cols))

    for u in tqdm(range(num_nodes), desc="Scanning Nodes"):
        row_sim = sim_np[u].copy()
        row_sim[u] = -1
        top_indices = np.argpartition(row_sim, -2 * k)[-2 * k:]

        pairs = []
        valid_vs = []
        for v in top_indices:
            if (u, v) not in existing_set:
                pairs.append(np.concatenate([features[u], features[v]]))
                valid_vs.append(v)

        if pairs:
            pairs_tensor = torch.FloatTensor(np.array(pairs)).to(device)
            with torch.no_grad():
                scores = model(pairs_tensor).cpu().numpy().flatten()
            best_idx = np.argsort(scores)[-k:]
            for idx in best_idx:
                candidates_to_check.append({"u": u, "v": valid_vs[idx], "type": "add"})

        neighbors = adj[u].nonzero()[1]
        if len(neighbors) > 0:
            pairs_del = []
            for v in neighbors:
                pairs_del.append(np.concatenate([features[u], features[v]]))
            pairs_tensor = torch.FloatTensor(np.array(pairs_del)).to(device)
            with torch.no_grad():
                scores = model(pairs_tensor).cpu().numpy().flatten()
            worst_idx = np.argsort(scores)[:k]
            for idx in worst_idx:
                candidates_to_check.append({"u": u, "v": neighbors[idx], "type": "del"})

    unique_candidates = {}
    for item in candidates_to_check:
        u, v = sorted((item["u"], item["v"]))
        key = (u, v)
        if key not in unique_candidates:
            unique_candidates[key] = item["type"]

    print(f"Generated {len(unique_candidates)} unique candidate edges for LLM verification.")
    return unique_candidates


def run_llm_verification(data_name,
                         data_type="normal",
                         data_root=str(DEFAULT_DATA_ROOT),
                         node_ratio=None,
                         edge_ratio=None,
                         modify_ratio=None,
                         llm_model_path=None,
                         device=None,
                         batch_size=16):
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
    adj = dataset.adj
    features = dataset.x.cpu().numpy() if torch.is_tensor(dataset.x) else np.asarray(dataset.x)

    device = resolve_device_spec(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mlp = train_mlp_predictor(features, adj, device)
    candidates = get_candidates(mlp, features, adj, k=K_CANDIDATES, device=device)

    print(f"Loading Llama-3 from {llm_model_path}...")
    tokenizer, model = load_causal_lm(llm_model_path, device=device)

    try:
        template_l, template_r = get_prompt_template(data_name, prompt_type="edge")
    except Exception:
        print(f"Warning: could not get template for {data_name}, using default.")
        template_l = "Do these two papers belong to the same category? "
        template_r = "Answer True or False."

    candidate_list = list(candidates.items())
    prompts = []
    for (u, v), _action_type in candidate_list:
        text_u = texts[u][:1000]
        text_v = texts[v][:1000]
        prompts.append(format_binary_edge_prompt(template_l, template_r, text_u, text_v))

    print("Starting LLM verification...")
    responses = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=10,
        progress_desc="Verifying Candidates",
    )

    results = []
    for ((u, v), action_type), response in zip(candidate_list, responses):
        is_true = parse_binary_connection_decision(response)
        final_action = "keep"

        if action_type == "add" and is_true:
            final_action = "add"
        elif action_type == "del" and not is_true:
            final_action = "del"

        if final_action != "keep":
            results.append([u, v, 1 if final_action == "add" else -1])

    save_path = save_array_artifact(
        array=np.array(results),
        filename="graphedit_structure_actions.npy",
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer="methods.graphedit_prep",
        extra={
            "llm_model_path": llm_model_path,
            "feature_source": "dataset.x_from_processed_x",
            "method": "GraphEdit",
        },
    )
    print(f"Saved {len(results)} actions to {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphEdit preprocessing entry point")
    parser.add_argument("--data", required=True, help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset root directory")
    parser.add_argument("--data_type", default="normal", help="Scenario type")
    parser.add_argument("--node_ratio", type=float, default=None)
    parser.add_argument("--edge_ratio", type=float, default=None)
    parser.add_argument("--modify_ratio", type=float, default=None)
    parser.add_argument("--llm_model_path", default=None, help="Override LLM model path")
    parser.add_argument("--batch_size", type=int, default=16, help="LLM inference batch size")
    add_device_arguments(parser, default_device="cuda", device_help="LLM / MLP device")
    args = parser.parse_args()
    args.device = resolve_device_spec(args.device, args.gpu_id)

    run_llm_verification(
        data_name=args.data,
        data_root=args.data_root,
        data_type=args.data_type,
        node_ratio=args.node_ratio,
        edge_ratio=args.edge_ratio,
        modify_ratio=args.modify_ratio,
        llm_model_path=args.llm_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )
