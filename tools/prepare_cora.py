"""Convert the pinned Graph-COM Cora bundle to the OpenRTAG input layout."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


SOURCE_REVISION = "c9fc08d286d11f164ea8cb61ded3179d23037f05"
SOURCE_SHA256 = "58effe764f4f0a15363d2b168445c2c66dc81220e51621d74156f7139d8ee2ad"


class UnusedArrayMetadata:
    def __setstate__(self, state):
        pass


def _ignore_numpy_array(*args):
    return UnusedArrayMetadata()


# The pinned bundle serializes NumPy arrays for upstream split metadata.
# Bind its original pickle name while leaving those splits unused.
_ignore_numpy_array.__module__ = "numpy.core.multiarray"
_ignore_numpy_array.__name__ = "_reconstruct"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="Pinned Cora processed_data.pt")
    parser.add_argument("--data_root", default=Path("datasets"), type=Path)
    args = parser.parse_args()

    with args.bundle.open("rb") as bundle:
        if file_digest(bundle, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Bundle checksum differs from the pinned Graph-COM Cora release.")
        bundle.seek(0)

        import numpy as np
        import torch
        from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage

        allowed_types = [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage,
                         _ignore_numpy_array, UnusedArrayMetadata, np.ndarray, np.dtype,
                         type(np.dtype("int32")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(allowed_types):
            graph = torch.load(bundle, map_location="cpu", weights_only=True)

    labels = graph.y.numpy().reshape(-1)
    edges = graph.edge_index.numpy()
    texts = graph.raw_texts
    if len(labels) != 2708 or len(texts) != len(labels) or len(set(labels)) != 7:
        raise ValueError("Unexpected Cora text or label dimensions.")
    if edges.shape != (2, 10556) or edges.min() < 0 or edges.max() >= len(labels):
        raise ValueError("Unexpected Cora edge dimensions or node IDs.")
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("Expected one text string per Cora node.")

    dataset = args.data_root / "cora"
    dataset.mkdir(parents=True, exist_ok=False)
    raw = dataset / "raw"
    raw.mkdir()
    np.save(raw / "edge_index.npy", edges)
    np.save(raw / "y.npy", labels)
    (raw / "x_text.json").write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
    source = {"dataset": "Graph-COM/Text-Attributed-Graphs", "revision": SOURCE_REVISION,
              "bundle_sha256": SOURCE_SHA256}
    (raw / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(labels)} Cora nodes and {edges.shape[1]} edge entries in {raw}")


if __name__ == "__main__":
    main()
