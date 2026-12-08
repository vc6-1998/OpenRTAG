import json
import os
from datetime import datetime, timezone

from utils.path import resolve_data_root


def _ratio_to_str(value):
    if value is None:
        return "na"
    return str(value)


def build_scenario_key(data_type="normal",
                       node_ratio=None,
                       edge_ratio=None,
                       modify_ratio=None):
    return (
        f"{data_type}__"
        f"nr{_ratio_to_str(node_ratio)}__"
        f"er{_ratio_to_str(edge_ratio)}__"
        f"mr{_ratio_to_str(modify_ratio)}"
    )


def build_ratio_suffix(node_ratio=None,
                       edge_ratio=None,
                       modify_ratio=None):
    return (
        f"__nr{_ratio_to_str(node_ratio)}"
        f"__er{_ratio_to_str(edge_ratio)}"
        f"__mr{_ratio_to_str(modify_ratio)}"
    )


def build_artifact_filename(filename,
                            node_ratio=None,
                            edge_ratio=None,
                            modify_ratio=None):
    # Artifact files are grouped by scenario directory, while ratios stay in the filename.
    stem, ext = os.path.splitext(filename)
    return (
        f"{stem}{build_ratio_suffix(node_ratio=node_ratio, edge_ratio=edge_ratio, modify_ratio=modify_ratio)}{ext}"
    )


def get_dataset_dir(data_root, data_name):
    data_root = str(resolve_data_root(data_root))
    return os.path.join(data_root, data_name)


def get_processed_dir(data_root, data_name):
    return os.path.join(get_dataset_dir(data_root, data_name), "processed")


def get_artifacts_root(data_root, data_name):
    return os.path.join(get_dataset_dir(data_root, data_name), "artifacts")


def get_artifact_dir(data_root,
                     data_name,
                     data_type="normal",
                     node_ratio=None,
                     edge_ratio=None,
                     modify_ratio=None,
                     create=False):
    artifact_dir = os.path.join(
        get_artifacts_root(data_root, data_name),
        data_type,
    )
    if create:
        os.makedirs(artifact_dir, exist_ok=True)
    return artifact_dir


def get_artifact_path(data_root,
                      data_name,
                      filename,
                      data_type="normal",
                      node_ratio=None,
                      edge_ratio=None,
                      modify_ratio=None,
                      create=False):
    artifact_dir = get_artifact_dir(
        data_root=data_root,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=create,
    )
    artifact_filename = build_artifact_filename(
        filename,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    return os.path.join(artifact_dir, artifact_filename)


def resolve_artifact_path(data_root,
                          data_name,
                          filename,
                          data_type="normal",
                          node_ratio=None,
                          edge_ratio=None,
                          modify_ratio=None):
    scenario_path = get_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename=filename,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=False,
    )
    return scenario_path


def write_artifact_metadata(file_path,
                            data_name,
                            data_type="normal",
                            node_ratio=None,
                            edge_ratio=None,
                            modify_ratio=None,
                            producer=None,
                            extra=None):
    meta_base, _ = os.path.splitext(file_path)
    meta_path = f"{meta_base}.meta.json"
    metadata = {
        "data_name": data_name,
        "data_type": data_type,
        "scenario_key": build_scenario_key(
            data_type=data_type,
            node_ratio=node_ratio,
            edge_ratio=edge_ratio,
            modify_ratio=modify_ratio,
        ),
        "node_ratio": node_ratio,
        "edge_ratio": edge_ratio,
        "modify_ratio": modify_ratio,
        "producer": producer,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        metadata.update(extra)

    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=True, indent=2)


def get_preprocess_mode(config):
    mode = getattr(config, "preprocess_mode", "cache_only")
    if mode not in {"cache_only", "auto_generate"}:
        raise ValueError(
            f"Unsupported preprocess_mode: {mode}. "
            "Expected one of {'cache_only', 'auto_generate'}."
        )
    return mode


def ensure_artifact(file_path,
                    config=None,
                    logger=None,
                    artifact_name="artifact",
                    generator=None,
                    prepare_hint=None):
    if os.path.exists(file_path):
        return file_path

    mode = get_preprocess_mode(config) if config is not None else "cache_only"
    if mode == "auto_generate" and generator is not None:
        if logger is not None:
            logger.info(f"Generating missing {artifact_name} at {file_path}")
        generator()
        if os.path.exists(file_path):
            return file_path

    hint = ""
    if prepare_hint:
        hint = f" {prepare_hint}"

    raise FileNotFoundError(
        f"Missing {artifact_name}: {file_path}. "
        f"Current preprocess_mode={mode}.{hint}"
    )
