import torch
import torch.nn as nn
from dataprocess.scenarios import data_type_has_component
from utils.utils import adj_to_symmetric_norm, scipy_sparse_to_sparse_tensor
from task.utils import accuracy

def _build_edge_index(data, device):
    edge_index = torch.stack([data.edge.row, data.edge.col], dim=1)
    edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
    edge_index = torch.unique(edge_index, dim=0).t()
    return edge_index.to(device)


def _resolve_llm_features(data, features):
    if hasattr(data, 'llm_x'):
        return data.llm_x.to(features.device)
    # Fall back to semantic features themselves when no dedicated LLM embedding exists.
    return features


def _resolve_ofa_features(data, features):
    if not hasattr(data, "ofa_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        ofa_path = optional_paths.get("ofa_x", "<unresolved>")
        raise FileNotFoundError(
            "OFA backbone requires a precomputed prompt-style semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {ofa_path}\n"
            "Please run the OFA preprocess script first."
        )
    return getattr(data, "ofa_x").to(features.device)


def _resolve_graphtext_features(data, features):
    if not hasattr(data, "graphtext_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        graphtext_path = optional_paths.get("graphtext_x", "<unresolved>")
        raise FileNotFoundError(
            "GraphText backbone requires a precomputed text-space semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {graphtext_path}\n"
            "Please run the GraphText preprocess script first."
        )
    return getattr(data, "graphtext_x").to(features.device)


def _resolve_graphgpt_features(data, features):
    if not hasattr(data, "graphgpt_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        graphgpt_path = optional_paths.get("graphgpt_x", "<unresolved>")
        raise FileNotFoundError(
            "GraphGPT backbone requires a precomputed graph-instruction semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {graphgpt_path}\n"
            "Please run the GraphGPT preprocess script first."
        )
    return getattr(data, "graphgpt_x").to(features.device)


def _resolve_zerog_features(data, features):
    if not hasattr(data, "zerog_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        zerog_path = optional_paths.get("zerog_x", "<unresolved>")
        raise FileNotFoundError(
            "ZeroG backbone requires a precomputed zero-shot semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {zerog_path}\n"
            "Please run the ZeroG preprocess script first."
        )
    return getattr(data, "zerog_x").to(features.device)


def _resolve_engine_features(data, features):
    if not hasattr(data, "engine_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        engine_path = optional_paths.get("engine_x", "<unresolved>")
        raise FileNotFoundError(
            "ENGINE backbone requires a precomputed semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {engine_path}\n"
            "Please run the ENGINE preprocess script first."
        )
    return getattr(data, "engine_x").to(features.device)


def _resolve_giant_features(data, features):
    if not hasattr(data, "giant_x"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        giant_path = optional_paths.get("giant_x", "<unresolved>")
        raise FileNotFoundError(
            "GIANT backbone requires a precomputed graph-aware semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {giant_path}\n"
            "Please run the GIANT preprocess script first."
        )
    return getattr(data, "giant_x").to(features.device)


def _resolve_graphadapter_features(data, features):
    if not hasattr(data, "graphadapter_x_prompt"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        prompt_path = optional_paths.get("graphadapter_x_prompt", "<unresolved>")
        raise FileNotFoundError(
            "GraphAdapter backbone requires a precomputed prompted semantic artifact and does not allow silent fallback. "
            f"Missing required file:\n- {prompt_path}\n"
            "Please run the GraphAdapter preprocess script first."
        )
    return getattr(data, "graphadapter_x_prompt").to(features.device)


def _resolve_tape_features(data, features):
    if not hasattr(data, "tape_x_expl") or not hasattr(data, "tape_x_pred"):
        optional_paths = getattr(data, "_optional_feature_paths", {})
        expl_path = optional_paths.get("tape_x_expl", "<unresolved>")
        pred_path = optional_paths.get("tape_x_pred", "<unresolved>")
        raise FileNotFoundError(
            "TAPE backbone requires precomputed artifacts and does not allow silent fallback. "
            f"Missing required files:\n- {expl_path}\n- {pred_path}\n"
            "Please run the TAPE preprocess script first."
        )

    orig_x = getattr(data, "tape_x_orig").to(features.device) if hasattr(data, "tape_x_orig") else features
    expl_x = getattr(data, "tape_x_expl").to(features.device)
    pred_x = getattr(data, "tape_x_pred").to(features.device)
    return {
        "orig": orig_x,
        "expl": expl_x,
        "pred": pred_x,
    }


def _build_node_model(data, device, hidden_dim, gnn_type, num_heads, dropout):
    if gnn_type == 'gcn':
        from backbone.gcn import GCN

        adj_matrix = adj_to_symmetric_norm(data.adj)
        adj_matrix = scipy_sparse_to_sparse_tensor(adj_matrix).to(device)
        model = GCN(data.x.shape[1], hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'gat':
        from backbone.gat import GAT

        adj_matrix = _build_edge_index(data, device)
        model = GAT(data.x.shape[1], hidden_dim, data.num_classes, num_heads, dropout).to(device)
    elif gnn_type == 'graphsage':
        from backbone.graphsage import GraphSAGE

        adj_matrix = _build_edge_index(data, device)
        model = GraphSAGE(data.x.shape[1], hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'ofa':
        from backbone.ofa import OFA

        adj_matrix = _build_edge_index(data, device)
        ofa_feat_dim = data.ofa_x.shape[1] if hasattr(data, 'ofa_x') else data.x.shape[1]
        model = OFA(data.x.shape[1], ofa_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'graphtext':
        from backbone.graphtext import GraphText

        adj_matrix = _build_edge_index(data, device)
        graphtext_feat_dim = data.graphtext_x.shape[1] if hasattr(data, 'graphtext_x') else data.x.shape[1]
        model = GraphText(data.x.shape[1], graphtext_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'graphgpt':
        from backbone.graphgpt import GraphGPT

        adj_matrix = _build_edge_index(data, device)
        graphgpt_feat_dim = data.graphgpt_x.shape[1] if hasattr(data, 'graphgpt_x') else data.x.shape[1]
        model = GraphGPT(data.x.shape[1], graphgpt_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'zerog':
        from backbone.zerog import ZeroG

        adj_matrix = _build_edge_index(data, device)
        zerog_feat_dim = data.zerog_x.shape[1] if hasattr(data, 'zerog_x') else data.x.shape[1]
        model = ZeroG(data.x.shape[1], zerog_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'giant':
        from backbone.giant import GIANT

        adj_matrix = _build_edge_index(data, device)
        giant_feat_dim = data.giant_x.shape[1] if hasattr(data, 'giant_x') else data.x.shape[1]
        model = GIANT(data.x.shape[1], giant_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'engine':
        from backbone.engine import ENGINE

        adj_matrix = _build_edge_index(data, device)
        engine_feat_dim = data.engine_x.shape[1] if hasattr(data, 'engine_x') else data.x.shape[1]
        model = ENGINE(data.x.shape[1], engine_feat_dim, hidden_dim, data.num_classes, dropout).to(device)
    elif gnn_type == 'graphadapter':
        from backbone.graphadapter import GraphAdapter

        adj_matrix = _build_edge_index(data, device)
        prompt_feat_dim = data.graphadapter_x_prompt.shape[1] if hasattr(data, 'graphadapter_x_prompt') else data.x.shape[1]
        model = GraphAdapter(
            data.x.shape[1], prompt_feat_dim, hidden_dim, data.num_classes, dropout
        ).to(device)
    elif gnn_type == 'tape':
        from backbone.tape import TAPE

        adj_matrix = _build_edge_index(data, device)
        orig_feat_dim = data.tape_x_orig.shape[1] if hasattr(data, 'tape_x_orig') else data.x.shape[1]
        expl_feat_dim = data.tape_x_expl.shape[1] if hasattr(data, 'tape_x_expl') else (
            data.llm_x.shape[1] if hasattr(data, 'llm_x') else data.x.shape[1]
        )
        pred_feat_dim = data.tape_x_pred.shape[1] if hasattr(data, 'tape_x_pred') else expl_feat_dim
        model = TAPE(
            orig_feat_dim, expl_feat_dim, pred_feat_dim, hidden_dim, data.num_classes, num_heads, dropout
        ).to(device)
    elif gnn_type == 'llm_gnn_enhanced':
        from backbone.llm_gnn_enhanced import LLMGNNEnhanced

        adj_matrix = _build_edge_index(data, device)
        llm_feat_dim = data.llm_x.shape[1] if hasattr(data, 'llm_x') else data.x.shape[1]
        model = LLMGNNEnhanced(
            data.x.shape[1], llm_feat_dim, hidden_dim, data.num_classes, num_heads, dropout
        ).to(device)
    elif gnn_type == 'gnn_llm_enhanced':
        from backbone.gnn_llm_enhanced import GNNLLMEnhanced

        adj_matrix = _build_edge_index(data, device)
        llm_hidden_dim = data.llm_x.shape[1] if hasattr(data, 'llm_x') else data.x.shape[1]
        model = GNNLLMEnhanced(
            data.x.shape[1], hidden_dim, llm_hidden_dim, data.num_classes, dropout
        ).to(device)
    elif gnn_type == 'hybrid_llm_gnn':
        from backbone.hybrid_llm_gnn import HybridLLMGNN

        adj_matrix = _build_edge_index(data, device)
        llm_feat_dim = data.llm_x.shape[1] if hasattr(data, 'llm_x') else data.x.shape[1]
        model = HybridLLMGNN(
            data.x.shape[1], llm_feat_dim, hidden_dim, data.num_classes, num_heads, dropout
        ).to(device)
    else:
        raise NotImplementedError(f"Unsupported node classification backbone: {gnn_type}")
    return model, adj_matrix


def node_classification_task(data, logger, device, hidden_dim, gnn_type, num_heads=8, lr=0.01, weight_decay=5e-4, epochs=200, dropout=0.5,
                                imbtype='normal', debug=False):

    model, adj_matrix = _build_node_model(data, device, hidden_dim, gnn_type, num_heads, dropout)

    features = data.x.to(device) # [2708,384] 
    labels = data.y.to(device)   # [2708,]
    llm_features = _resolve_llm_features(data, features)
    ofa_features = _resolve_ofa_features(data, features) if gnn_type == 'ofa' else None
    graphtext_features = _resolve_graphtext_features(data, features) if gnn_type == 'graphtext' else None
    graphgpt_features = _resolve_graphgpt_features(data, features) if gnn_type == 'graphgpt' else None
    zerog_features = _resolve_zerog_features(data, features) if gnn_type == 'zerog' else None
    engine_features = _resolve_engine_features(data, features) if gnn_type == 'engine' else None
    giant_features = _resolve_giant_features(data, features) if gnn_type == 'giant' else None
    graphadapter_features = _resolve_graphadapter_features(data, features) if gnn_type == 'graphadapter' else None
    tape_features = _resolve_tape_features(data, features) if gnn_type == 'tape' else None

    ### 针对label imbalance的特殊评估规则
    if data_type_has_component(imbtype, 'label_imbalance'):
        # Find minority class
        classes, counts = torch.unique(data.y, return_counts=True)
        class_count_dict = {int(cls): int(cnt) for cls, cnt in zip(classes, counts)}
        avg_count = sum(class_count_dict.values()) / len(class_count_dict)
        # print(avg_count)
        minority_classes = [cls for cls, cnt in class_count_dict.items() if cnt < avg_count]
        
        val_mask = []
        test_mask = []
        for node_id in data.val_idx:
            if labels[node_id].item() in minority_classes:
                val_mask.append(node_id)
        for node_id in data.test_idx:
            if labels[node_id].item() in minority_classes:
                test_mask.append(node_id)
        train_mask = torch.tensor(data.train_idx).to(device)
        val_mask = torch.tensor(val_mask).to(device)
        test_mask = torch.tensor(test_mask).to(device)

    else:
        train_mask = torch.tensor(data.train_idx).to(device)
        val_mask = torch.tensor(data.val_idx).to(device)
        test_mask = torch.tensor(data.test_idx).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_val = 0
    best_test = 0

    for epoch in range(epochs):
        model.train()

        if gnn_type == 'tape':
            logits = model(features, tape_features, adj_matrix)
        elif gnn_type == 'ofa':
            logits = model(features, ofa_features, adj_matrix)
        elif gnn_type == 'graphtext':
            logits = model(features, graphtext_features, adj_matrix)
        elif gnn_type == 'graphgpt':
            logits = model(features, graphgpt_features, adj_matrix)
        elif gnn_type == 'zerog':
            logits = model(features, zerog_features, adj_matrix)
        elif gnn_type == 'engine':
            logits = model(features, engine_features, adj_matrix)
        elif gnn_type == 'giant':
            logits = model(features, giant_features, adj_matrix)
        elif gnn_type == 'graphadapter':
            logits = model(features, graphadapter_features, adj_matrix)
        elif gnn_type in [
            'llm_gnn_enhanced',
            'hybrid_llm_gnn',
        ]:
            logits = model(features, llm_features, adj_matrix)
        else:
            logits = model(features, adj_matrix)
        
        # 等价于调用 model.forward()
        loss = loss_fn(logits[train_mask], labels[train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc_train = accuracy(logits[train_mask], labels[train_mask])
            acc_val = accuracy(logits[val_mask], labels[val_mask])
            acc_test = accuracy(logits[test_mask], labels[test_mask])

        if acc_val > best_val:
            best_val = acc_val
            best_test = acc_test

        if debug:
            logger.info(f"[Epoch {epoch+1}] Loss: {loss.item():.4f} | Train Acc: {acc_train:.4f} | Val Acc: {acc_val:.4f} | Test Acc: {acc_test:.4f}")


    logger.info(f"Best Val: {best_val:.4f} | Best Test: {best_test:.4f}")

    return {
        "primary_metric": "accuracy",
        "best_val": float(best_val),
        "best_test": float(best_test),
    }
