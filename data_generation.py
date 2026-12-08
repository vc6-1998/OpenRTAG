import argparse
import random
from datetime import datetime

from dataprocess.scenarios import VALID_DEGRADATIONS, VALID_MODALITIES, parse_single_data_type
from logger import Logger
from utils.path import DEFAULT_DATA_ROOT, resolve_data_root, resolve_log_path


GEN_TYPES = [
    f"{modality}_{degradation}"
    for modality in VALID_MODALITIES
    for degradation in VALID_DEGRADATIONS
]


def normalize_gen_types(values):
    tokens = ",".join(values).lower().replace("-", " ").split(",")
    selected = list(dict.fromkeys("_".join(token.split()) for token in tokens if token.strip()))
    if selected == ["all"]:
        return GEN_TYPES.copy()
    if not selected:
        raise ValueError("Provide at least one generation target.")
    for data_type in selected:
        parse_single_data_type(data_type)
    return selected


def main():
    parser = argparse.ArgumentParser(description="Generate OpenRTAG scenario artifacts.")
    parser.add_argument("--data_name", default="cora", help="Dataset name")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="Dataset directory")
    parser.add_argument("--log_dir", help="Log root (default: log/)")
    parser.add_argument("--seed", type=int, default=42, help="Generation seed")
    parser.add_argument("--node_ratio", type=float, default=0.2, help="Node selection ratio")
    parser.add_argument("--modify_ratio", type=float, default=0.8, help="Text modification ratio")
    parser.add_argument("--edge_ratio", type=float, default=0.4, help="Edge modification ratio")
    parser.add_argument(
        "--gen_types", nargs="+", default=["all"],
        help="Choose all or one or more of: " + ", ".join(GEN_TYPES),
    )
    args = parser.parse_args()
    try:
        gen_types = normalize_gen_types(args.gen_types)
    except ValueError as exc:
        parser.error(str(exc))

    import numpy as np
    import torch

    from dataprocess.undesirable_data import UndesirableDataGenerator
    from dataprocess.undir import UnDirDataset

    args.data_root = str(resolve_data_root(args.data_root))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    log_dir = resolve_log_path(args.log_dir) / "problem_data" / args.data_name
    timestamp = datetime.now().strftime("%Y-%m-%dT%H.%M.%S.%f")
    logger = Logger(str(log_dir / f"seed{args.seed}__{timestamp}.log"))
    logger.info(f"Generation arguments: {vars(args)}")
    logger.info(f"Scenarios: {gen_types}")

    dataset = UnDirDataset(args.data_name, args.data_root, 100, need_graph=False)
    prepare_text = any(data_type.startswith("text_") for data_type in gen_types)
    generator = UndesirableDataGenerator(dataset, args, logger, prepare_text=prepare_text)

    for data_type in gen_types:
        modality, degradation = parse_single_data_type(data_type)
        logger.info(f"Generating {data_type}")
        scenario = getattr(generator, f"{degradation}_gen")
        operator = getattr(scenario, f"generate_{data_type}")
        if modality == "text":
            operator(save=True)
        else:
            operator()
    logger.info("Data generation completed.")


if __name__ == "__main__":
    main()
