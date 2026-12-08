import argparse
import json
import os
import re
import time
from numbers import Number
from tempfile import mkstemp

from baseline.registry import load_baseline
from dataprocess.scenarios import parse_data_type
from logger import Logger
from utils.path import (
    DEFAULT_DATA_ROOT,
    DEFAULT_LOG_ROOT,
    atomic_output,
    resolve_data_root,
    resolve_log_path,
)

_PRIMARY_METRIC_BY_TASK = {
    "node_classification": "accuracy",
    "node_clustering": "nmi",
    "link_prediction": "auc",
}


def _sync_cuda(device):
    import torch

    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return
    try:
        torch.cuda.synchronize(torch.device(device))
    except Exception:
        torch.cuda.synchronize()


def _reset_cuda_peak_memory(device):
    import torch

    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return
    try:
        dev = torch.device(device)
        torch.cuda.reset_peak_memory_stats(dev)
    except Exception:
        torch.cuda.reset_peak_memory_stats()


def _get_cuda_peak_memory_mb(device):
    import torch

    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return None
    try:
        return float(torch.cuda.max_memory_allocated(torch.device(device)) / (1024 ** 2))
    except Exception:
        return float(torch.cuda.max_memory_allocated() / (1024 ** 2))


def _normalize_eval_result(task_type, result):
    primary_metric = _PRIMARY_METRIC_BY_TASK.get(task_type, "score")

    if isinstance(result, dict):
        normalized = {}
        for key, value in result.items():
            if isinstance(value, Number):
                normalized[key] = float(value)
            else:
                normalized[key] = value
        normalized.setdefault("primary_metric", primary_metric)
        if "best_test" not in normalized:
            score = normalized.get("score")
            if isinstance(score, Number):
                normalized["best_test"] = float(score)
        return normalized

    if isinstance(result, Number):
        return {
            "primary_metric": primary_metric,
            "best_test": float(result),
        }

    if result is None:
        return {"primary_metric": primary_metric}

    return {
        "primary_metric": primary_metric,
        "raw_result": str(result),
    }


def _aggregate_numeric_fields(records):
    keys = set()
    for record in records:
        for key, value in record.items():
            if isinstance(value, Number):
                keys.add(key)

    summary = {}
    for key in sorted(keys):
        values = [float(record[key]) for record in records if isinstance(record.get(key), Number)]
        if not values:
            continue
        mean_val = sum(values) / len(values)
        if len(values) > 1:
            variance = sum((value - mean_val) ** 2 for value in values) / (len(values) - 1)
            std_val = variance ** 0.5
        else:
            std_val = 0.0

        summary[key] = {
            "mean": float(mean_val),
            "std": float(std_val),
            "min": float(min(values)),
            "max": float(max(values)),
            "count": len(values),
        }

    return summary


def _parse_args():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--seed", help="Random seed", type=int, default=2025)
    parser.add_argument("--data_name", help="Data name", type=str, default="cora")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset directory")
    parser.add_argument("--log_dir", default=str(DEFAULT_LOG_ROOT), help="Directory for experiment logs and metrics")

    parser.add_argument("--data_type", default="normal", help="Quality degradation scenario")
    parser.add_argument("--node_ratio", help="node ratio for modify", type=float, default=0.2)
    parser.add_argument("--modify_ratio", help="modify ratio for text", type=float, default=0.8)
    parser.add_argument("--edge_ratio", help="edge ratio for modify", type=float, default=0.4)
    parser.add_argument("--iter_time", help="Number of repeated experiments", type=int, default=1)
    parser.add_argument("--task", help="Downstream task type", type=str, default="node_classification")
    parser.add_argument("--device", help="cpu or cuda (default: auto-detect)")
    parser.add_argument("--gpu_id", help="CUDA GPU index used when --device is cuda", type=int, default=None)
    parser.add_argument("--baseline", help="Algorithm to optimize", type=str, default="base")
    parser.add_argument(
        "--backbone",
        help="Optional backbone override. When provided, it takes precedence over the config file.",
        type=str,
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--preprocess_mode",help="Artifact handling mode",type=str,choices=["cache_only", "auto_generate"],default=argparse.SUPPRESS,)
    parser.add_argument("--normal_ref",help="Optional normal-scenario reference score used to compute drop/robustness for this run.",type=float,default=None,)

    args = parser.parse_args()
    if args.iter_time < 1:
        parser.error("--iter_time must be at least 1")
    return args


def main():
    args = _parse_args()

    from config.load_config import load_conf
    from dataprocess.load_data import load_data
    from utils.common import seed_everything, time_str
    from utils.device import resolve_device_spec

    log_dir = resolve_log_path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.data_name}__{args.data_type}__{args.baseline}__{args.task}"
    run_name = re.sub(r"[^A-Za-z0-9_-]", "-", run_name)[:100]
    prefix = f"{run_name}__seed{args.seed}__{time_str()}__"
    descriptor, log_path = mkstemp(prefix=prefix, suffix=".txt", dir=log_dir)
    os.close(descriptor)
    logger = Logger(log_path)
    try:
        overall_start = time.perf_counter()

        args.data_root = str(resolve_data_root(args.data_root))
        args.device = resolve_device_spec(args.device, args.gpu_id)

        logger.info("Key arguments:")
        for key, value in vars(args).items():
            logger.info(f"[args] {key} = {value}")

        config = load_conf(
            task=args.task,
            imbtype=args.data_type,
            algorithm=args.baseline,
            data_name=args.data_name,
            logger=logger,
        )
        config.__dict__.update(vars(args))
        if not hasattr(config, "preprocess_mode"):
            config.preprocess_mode = "cache_only"

        component_data_types = parse_data_type(config.data_type)
        if len(component_data_types) == 2:
            logger.info(
                f"Q5 composite provenance: data_type={config.data_type}, "
                f"components={component_data_types}"
            )

        model_class = load_baseline(config.algorithm)
        seed_everything(config.seed)

        dataset = load_data(
            logger=logger,
            data_root=config.data_root,
            data_name=config.data_name,
            data_type=config.data_type,
            node_ratio=config.node_ratio,
            modify_ratio=config.modify_ratio,
            edge_ratio=config.edge_ratio,
            need_graph=config.need_graph,
        )
        graph_sizes = {
            "nodes": int(dataset.num_node),
            "edge_entries": len(dataset.edge.row),
        }
        logger.info(f"Dataset {config.data_name} {config.data_type} is loaded.")
        logger.info(f"Graph Summary: {graph_sizes['nodes']} nodes, {graph_sizes['edge_entries']} edges.")
        logger.info(f"Task Metadata: {dataset.num_classes} classes, {dataset.num_features} features per node.")
        split_sizes = {
            "train": len(dataset.train_idx),
            "validation": len(dataset.val_idx),
            "test": len(dataset.test_idx),
        }
        logger.info(
            f"Data Split: Train={split_sizes['train']}, "
            f"Val={split_sizes['validation']}, Test={split_sizes['test']}."
        )

        model = model_class(config=config, dataset=dataset, logger=logger)

        iter_records = []

        for i in range(config.iter_time):
            iter_seed = config.seed + i
            seed_everything(iter_seed)
            logger.info(f"[Iter {i+1}/{config.iter_time}] seed={iter_seed}")

            _sync_cuda(config.device)
            _reset_cuda_peak_memory(config.device)

            iter_start = time.perf_counter()

            train_start = time.perf_counter()
            model.train()
            _sync_cuda(config.device)
            train_duration_sec = time.perf_counter() - train_start

            eval_start = time.perf_counter()
            eval_result = model.evaluation(task_type=config.task, backbone_type=config.backbone)
            _sync_cuda(config.device)
            evaluation_duration_sec = time.perf_counter() - eval_start

            iteration_total_sec = time.perf_counter() - iter_start
            peak_memory_mb = _get_cuda_peak_memory_mb(config.device)

            metric_record = _normalize_eval_result(config.task, eval_result)
            metric_record["seed"] = int(iter_seed)
            metric_record["iter_index"] = int(i + 1)
            metric_record["train_duration_sec"] = float(train_duration_sec)
            metric_record["evaluation_duration_sec"] = float(evaluation_duration_sec)
            metric_record["iteration_total_sec"] = float(iteration_total_sec)
            if peak_memory_mb is not None:
                metric_record["gpu_peak_memory_mb"] = float(peak_memory_mb)

            best_test = metric_record.get("best_test")
            if isinstance(best_test, Number) and config.normal_ref is not None:
                metric_record["drop_vs_normal"] = float(config.normal_ref - best_test)
                if abs(config.normal_ref) > 1e-12:
                    metric_record["robust_score_vs_normal"] = float(best_test / config.normal_ref)
                else:
                    metric_record["robust_score_vs_normal"] = None

            logger.info(
                "[Iter Metrics] "
                f"primary={metric_record.get('primary_metric')} | "
                f"best_test={metric_record.get('best_test')} | "
                f"train_sec={train_duration_sec:.3f} | "
                f"eval_sec={evaluation_duration_sec:.3f} | "
                f"iter_sec={iteration_total_sec:.3f}"
                + (
                    f" | gpu_peak_mb={metric_record['gpu_peak_memory_mb']:.2f}"
                    if "gpu_peak_memory_mb" in metric_record
                    else ""
                )
            )

            iter_records.append(metric_record)

        overall_duration_sec = time.perf_counter() - overall_start
        aggregate = _aggregate_numeric_fields(iter_records)

        logger.info(f"Overall runtime: {overall_duration_sec:.3f} sec")
        for key in [
            "best_test",
            "best_val",
            "best_test_ap",
            "train_duration_sec",
            "evaluation_duration_sec",
            "iteration_total_sec",
            "gpu_peak_memory_mb",
            "drop_vs_normal",
            "robust_score_vs_normal",
        ]:
            if key in aggregate:
                stats = aggregate[key]
                logger.info(
                    f"[Summary] {key}: "
                    f"mean={stats['mean']:.6f} std={stats['std']:.6f} "
                    f"min={stats['min']:.6f} max={stats['max']:.6f}"
                )

        summary_payload = {
            "meta": {
                "algorithm": config.algorithm,
                "baseline": config.baseline,
                "task": config.task,
                "backbone": config.backbone,
                "data_name": config.data_name,
                "data_type": config.data_type,
                "component_data_types": component_data_types,
                "node_ratio": config.node_ratio,
                "edge_ratio": config.edge_ratio,
                "modify_ratio": config.modify_ratio,
                "seed": int(config.seed),
                "dataset_split_sizes": split_sizes,
                "graph_sizes": graph_sizes,
                "iter_time": int(config.iter_time),
                "device": config.device,
                "preprocess_mode": config.preprocess_mode,
                "config_source_data_type": getattr(
                    config,
                    "config_source_data_type",
                    config.data_type,
                ),
                "normal_ref": config.normal_ref,
                "overall_duration_sec": float(overall_duration_sec),
            },
            "iterations": iter_records,
            "aggregate": aggregate,
        }

        metrics_path = log_path + ".metrics.json"
        with atomic_output(metrics_path, "w", encoding="utf-8") as fp:
            json.dump(summary_payload, fp, ensure_ascii=False, indent=2)
        logger.info(f"Structured metrics saved to {metrics_path}")

    except Exception:
        logger.exception("Unhandled exception during main pipeline execution.")
        raise


if __name__ == "__main__":
    main()
