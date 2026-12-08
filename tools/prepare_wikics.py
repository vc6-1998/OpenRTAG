"""Convert the official Wiki-CS JSON pair into OpenRTAG raw inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from utils.path import DEFAULT_DATA_ROOT, resolve_data_root


def prepare_wikics(graph_path, metadata_path, data_root):
    dataset = data_root / "wikics"
    raw = dataset / "raw"
    if raw.exists() or (dataset / "processed").exists():
        raise FileExistsError(f"{dataset}: use a fresh data root for the public Wiki-CS export")

    with graph_path.open(encoding="utf-8") as stream:
        graph = json.load(stream)
    labels = np.asarray(graph["labels"])
    links = graph["links"]
    del graph
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)

    nodes = metadata["nodes"]
    if (
        labels.ndim != 1 or labels.dtype.kind not in "iu"
        or len(labels) == 0 or len(labels) != len(links) or len(labels) != len(nodes)
    ):
        raise ValueError("Wiki-CS labels, adjacency lists, and article metadata must align")
    classes = metadata["labels"]
    if any(classes.get(str(label)) != node["label"] for label, node in zip(labels, nodes)):
        raise ValueError("Wiki-CS metadata labels do not align with the graph's node order")

    pairs = np.asarray([(src, dst) for src, neighbours in enumerate(links) for dst in neighbours])
    if pairs.size and (pairs.dtype.kind not in "iu" or pairs.min() < 0 or pairs.max() >= len(labels)):
        raise ValueError("Wiki-CS links must contain integer endpoints in the node range")
    edges = pairs.astype(np.int64, copy=False).reshape(-1, 2).T
    texts = [f"{node['title']}:{' '.join(node['tokens'])}" for node in nodes]

    inputs = {}
    for role, path in (("graph", graph_path), ("metadata", metadata_path)):
        with path.open("rb") as stream:
            inputs[role] = {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    manifest = {
        "dataset": "wikics",
        "upstream": "https://github.com/pmernyei/wiki-cs-dataset",
        "inputs": inputs,
        "nodes": len(labels),
        "stored_edge_entries": edges.shape[1],
        "text": "Article title, colon, and space-joined source tokens in metadata node order",
    }

    dataset.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset) as temporary:
        staged = Path(temporary) / "raw"
        staged.mkdir()
        np.save(staged / "edge_index.npy", edges)
        np.save(staged / "y.npy", labels)
        with (staged / "x_text.json").open("w", encoding="utf-8") as stream:
            json.dump(texts, stream, ensure_ascii=False)
        (staged / "source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(raw)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph_json", required=True, type=Path, help="Official Wiki-CS data.json")
    parser.add_argument("--metadata_json", required=True, type=Path, help="Official Wiki-CS metadata.json")
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT, help="Destination dataset root")
    args = parser.parse_args()
    try:
        raw = prepare_wikics(args.graph_json, args.metadata_json, resolve_data_root(args.data_root))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Prepared Wiki-CS inputs in {raw}")


if __name__ == "__main__":
    main()
