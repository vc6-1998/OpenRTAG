import os

from utils.path import resolve_data_root


def get_processed_base_feature_path(data_root, data_name):
    data_root = str(resolve_data_root(data_root))
    return os.path.join(data_root, data_name, "processed", "x.npy")


def get_processed_text_feature_path(data_root,
                                    data_name,
                                    data_type,
                                    node_ratio,
                                    edge_ratio,
                                    modify_ratio):
    data_root = str(resolve_data_root(data_root))
    modal, prob = data_type.split("_", 1)
    if modal != "text":
        raise ValueError(f"Expected text_* data_type, got: {data_type}")
    return os.path.join(
        data_root,
        data_name,
        "processed",
        prob,
        "text",
        f"x_{node_ratio}_{modify_ratio}.npy",
    )


def get_processed_text_source_path(data_root,
                                   data_name,
                                   data_type,
                                   node_ratio,
                                   modify_ratio):
    data_root = str(resolve_data_root(data_root))
    modal, prob = data_type.split("_", 1)
    if modal != "text":
        raise ValueError(f"Expected text_* data_type, got: {data_type}")
    return os.path.join(
        data_root,
        data_name,
        "processed",
        prob,
        "text",
        f"x_text_{node_ratio}_{modify_ratio}.npy",
    )


def resolve_processed_feature_path(data_root,
                                   data_name,
                                   data_type,
                                   node_ratio,
                                   edge_ratio,
                                   modify_ratio):
    if data_type and data_type.startswith("text_"):
        return get_processed_text_feature_path(
            data_root=data_root,
            data_name=data_name,
            data_type=data_type,
            node_ratio=node_ratio,
            edge_ratio=edge_ratio,
            modify_ratio=modify_ratio,
        )
    return get_processed_base_feature_path(data_root=data_root, data_name=data_name)
