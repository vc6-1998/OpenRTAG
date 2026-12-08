import argparse
import os
from typing import Any

import yaml

from dataprocess.scenarios import (
    is_composite_data_type,
    parse_composite_data_type,
    parse_data_type,
)


_RESERVED_FLAT_KEYS = {
    "algorithm",
    "task",
    "backbone",
    "data_name",
    "data_root",
    "data_type",
    "node_ratio",
    "edge_ratio",
    "modify_ratio",
    "iter_time",
    "device",
    "seed",
    "baseline",
    "debug",
    "need_graph",
    "preprocess_mode",
    "lr",
    "weight_decay",
    "hidden_dim",
    "dropout",
    "epochs",
}

_SECTION_NAMES = ("method", "downstream", "preprocess", "runtime", "meta")


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return argparse.Namespace(**{key: _to_namespace(val) for key, val in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


def _setdefault_nested(config: dict, section: str, key: str, value: Any) -> None:
    section_dict = config.setdefault(section, {})
    if not isinstance(section_dict, dict):
        return
    section_dict.setdefault(key, value)


def _inject_defaults(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("YAML config must be a mapping at the top level.")

    if "preprocess_mode" in config:
        _setdefault_nested(config, "preprocess", "mode", config["preprocess_mode"])
    else:
        _setdefault_nested(config, "preprocess", "mode", "cache_only")

    return config


def _flatten_config(config: dict) -> dict:
    flat = {}

    for key, value in config.items():
        if isinstance(value, dict):
            continue
        flat[key] = value

    downstream = config.get("downstream", {})
    if isinstance(downstream, dict):
        for key, value in downstream.items():
            flat.setdefault(key, value)

    runtime = config.get("runtime", {})
    if isinstance(runtime, dict):
        for key, value in runtime.items():
            flat.setdefault(key, value)

    preprocess = config.get("preprocess", {})
    if isinstance(preprocess, dict):
        for key, value in preprocess.items():
            alias = "preprocess_mode" if key == "mode" else key
            flat.setdefault(alias, value)

    method = config.get("method", {})
    if isinstance(method, dict):
        for key, value in method.items():
            if key in _RESERVED_FLAT_KEYS:
                flat.setdefault(f"method_{key}", value)
            else:
                flat.setdefault(key, value)

    flat.setdefault("preprocess_mode", "cache_only")
    return flat


def _build_config_namespace(config: dict) -> argparse.Namespace:
    namespace = argparse.Namespace()

    for key, value in config.items():
        setattr(namespace, key, _to_namespace(value))

    for key, value in _flatten_config(config).items():
        setattr(namespace, key, value)

    return namespace


def _log_config(logger: Any, config: dict) -> None:
    flat_keys = [key for key, value in config.items() if not isinstance(value, dict)]

    if flat_keys:
        logger.info("Loaded top-level config:")
        for key in flat_keys:
            logger.info(f"[config][top] {key} = {config[key]}")

    nested_sections = [section for section in _SECTION_NAMES if isinstance(config.get(section), dict)]
    if nested_sections:
        logger.info("Loaded nested config sections:")
        for section in nested_sections:
            for key, value in config[section].items():
                logger.info(f"[config][{section}] {key} = {value}")
    else:
        logger.info("[config][info] flat config detected; nested sections were not provided")

    method = config.get("method", {})
    downstream = config.get("downstream", {})
    preprocess = config.get("preprocess", {})
    runtime = config.get("runtime", {})

    alias_lines = []
    if isinstance(method, dict) and "epochs" in method:
        alias_lines.append(f"method_epochs = {method['epochs']}")
    if isinstance(method, dict) and "hidden_dim" in method:
        alias_lines.append(f"method_hidden_dim = {method['hidden_dim']}")
    if isinstance(downstream, dict) and "epochs" in downstream:
        alias_lines.append(f"epochs = {downstream['epochs']}")
    if isinstance(preprocess, dict) and "mode" in preprocess:
        alias_lines.append(f"preprocess_mode = {preprocess['mode']}")
    if isinstance(runtime, dict) and "debug" in runtime:
        alias_lines.append(f"debug = {runtime['debug']}")

    if alias_lines:
        logger.info("Resolved compatibility aliases:")
        for line in alias_lines:
            logger.info(f"[alias] {line}")

    if isinstance(method, dict) and isinstance(downstream, dict):
        overlap = sorted(set(method.keys()) & set(downstream.keys()))
        for key in overlap:
            logger.info(
                f"[config][warn] method.{key} and downstream.{key} both exist; "
                f"flat config.{key} resolves to downstream.{key}"
            )


def _candidate_paths(config_dir: str, task: str, imbtype: str, algorithm: str, data_name: str):
    candidates = [
        os.path.join(config_dir, task, imbtype, f"{algorithm}_{data_name}.yml"),
        os.path.join(config_dir, task, imbtype, f"{algorithm}.yml"),
        os.path.join(config_dir, "node_classification", imbtype, f"{algorithm}_{data_name}.yml"),
        os.path.join(config_dir, "node_classification", imbtype, f"{algorithm}.yml"),
    ]

    if data_name != "cora":
        candidates.extend([
            os.path.join(config_dir, task, imbtype, f"{algorithm}_cora.yml"),
            os.path.join(config_dir, "node_classification", imbtype, f"{algorithm}_cora.yml"),
        ])

    seen = set()
    ordered = []
    for path in candidates:
        if path not in seen:
            ordered.append(path)
            seen.add(path)
    return ordered


def load_conf(task: str, imbtype: str, algorithm: str, data_name: str, logger: Any):
    parse_data_type(imbtype)
    config_dir = os.path.dirname(__file__)
    config_data_types = [imbtype]
    if is_composite_data_type(imbtype):
        config_data_types.extend(parse_composite_data_type(imbtype))
        config_data_types.append("normal")

    config_path = None
    config_source_data_type = None
    candidates = []
    for config_data_type in config_data_types:
        data_type_candidates = _candidate_paths(
            config_dir,
            task,
            config_data_type,
            algorithm,
            data_name,
        )
        candidates.extend(data_type_candidates)
        for path in data_type_candidates:
            if os.path.exists(path):
                config_path = path
                config_source_data_type = config_data_type
                break
        if config_path is not None:
            break

    if config_path is None:
        pretty = "\n".join(candidates)
        raise FileNotFoundError(
            "Config file not found. Tried the following paths:\n" + pretty
        )

    if config_source_data_type != imbtype:
        logger.info(
            f"Composite config fallback: {imbtype} -> "
            f"{config_source_data_type} ({config_path})"
        )
    logger.info(f"Loading config file from {config_path}")

    with open(config_path, "r", encoding="utf-8") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}")

    config = _inject_defaults(config)
    _log_config(logger, config)
    namespace = _build_config_namespace(config)
    namespace.config_source_data_type = config_source_data_type
    namespace.config_path = config_path
    return namespace
