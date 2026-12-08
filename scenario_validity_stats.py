import argparse
from pathlib import Path

from utils.path import resolve_data_root
from utils.scenario_validity import (
    compute_scenario_validity_record,
    default_output_dir,
    flatten_record_for_tsv,
    load_clean_reference,
    scenario_list_from_arg,
    write_json,
    write_tsv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute internal scenario-validity statistics for OpenRTAG scenarios."
    )
    parser.add_argument("--data_name", type=str, default="cora", help="Dataset name")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root (defaults to repo datasets/)")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["all"],
        help="Scenario list or 'all'. Supports: normal and the 9 degradation scenarios.",
    )
    parser.add_argument("--node_ratio", type=float, default=0.4, help="Node ratio used by the scenario")
    parser.add_argument("--edge_ratio", type=float, default=0.4, help="Edge ratio used by the scenario")
    parser.add_argument("--modify_ratio", type=float, default=0.8, help="Modify ratio used by the scenario")
    parser.add_argument("--seed", type=int, default=2025, help="Seed used to reproduce clean train/val/test split-dependent stats")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (default: log/scenario_validity/)")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["json", "tsv"],
        choices=["json", "tsv"],
        help="Output formats",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    data_root = str(resolve_data_root(args.data_root))
    scenarios = scenario_list_from_arg(args.scenarios)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    clean = load_clean_reference(
        data_name=args.data_name,
        data_root=data_root,
        seed=args.seed,
    )

    records = []
    for scenario in scenarios:
        record = compute_scenario_validity_record(
            clean=clean,
            data_root=data_root,
            data_name=args.data_name,
            scenario=scenario,
            node_ratio=args.node_ratio,
            edge_ratio=args.edge_ratio,
            modify_ratio=args.modify_ratio,
            seed=args.seed,
        )
        records.append(record)

    payload = {
        "meta": {
            "data_name": args.data_name,
            "data_root": data_root,
            "seed": int(args.seed),
            "node_ratio": float(args.node_ratio),
            "edge_ratio": float(args.edge_ratio),
            "modify_ratio": float(args.modify_ratio),
            "scenarios": scenarios,
        },
        "records": records,
    }

    stem = (
        f"{args.data_name}__"
        f"nr{args.node_ratio}__"
        f"er{args.edge_ratio}__"
        f"mr{args.modify_ratio}__"
        f"scenario_validity"
    )

    if "json" in args.formats:
        json_path = output_dir / f"{stem}.json"
        write_json(json_path, payload)
        print(f"[scenario_validity] json={json_path}")

    if "tsv" in args.formats:
        tsv_path = output_dir / f"{stem}.tsv"
        write_tsv(tsv_path, [flatten_record_for_tsv(r) for r in records])
        print(f"[scenario_validity] tsv={tsv_path}")

    print(f"[scenario_validity] dataset={args.data_name} scenarios={len(records)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
