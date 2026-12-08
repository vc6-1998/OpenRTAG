"""Export one CSV row per recorded training seed."""

import argparse
import csv
import json
import sys

from utils.path import atomic_output, resolve_log_path, resolve_repo_path


FILTER_FIELDS = ("data_name", "data_type", "baseline", "backbone", "task")
META_FIELDS = (
    *FILTER_FIELDS,
    "algorithm",
    "node_ratio",
    "edge_ratio",
    "modify_ratio",
    "config_source_data_type",
    "device",
    "preprocess_mode",
    "normal_ref",
)
CSV_FIELDS = (
    "metrics_file",
    *META_FIELDS,
    "run_seed",
    "seed",
    "iter_index",
    "primary_metric",
    "best_test",
)


def collect_rows(log_dir, filters):
    rows = []
    for path in sorted(log_dir.glob("*.metrics.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            meta = report["meta"]
            if any(meta.get(field) != value for field, value in filters.items()):
                continue
            run = {field: meta.get(field) for field in META_FIELDS}
            for iteration in report["iterations"]:
                rows.append({
                    **iteration,
                    **run,
                    "metrics_file": path.name,
                    "run_seed": meta["seed"],
                })
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Unable to read metrics from {path}: {exc}") from exc
    return rows


def write_csv(output, rows):
    extra_fields = {field for row in rows for field in row} - set(CSV_FIELDS)
    writer = csv.DictWriter(output, fieldnames=[*CSV_FIELDS, *sorted(extra_fields)], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", help="Directory containing metrics JSON files (default: log/)")
    for field in FILTER_FIELDS:
        parser.add_argument(f"--{field}", help=f"Filter by {field}")
    parser.add_argument("--output", help="CSV destination (default: stdout)")
    args = parser.parse_args()
    filters = {field: vars(args)[field] for field in FILTER_FIELDS if vars(args)[field] is not None}

    log_dir = resolve_log_path(args.log_dir)
    if not log_dir.is_dir():
        parser.error(f"Metrics directory does not exist: {log_dir}")
    try:
        rows = collect_rows(log_dir, filters)
    except ValueError as exc:
        parser.error(str(exc))

    if args.output:
        path = resolve_repo_path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(path, "w", encoding="utf-8") as output:
            write_csv(output, rows)
    else:
        write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
