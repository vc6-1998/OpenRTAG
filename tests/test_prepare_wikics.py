import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataprocess.raw_text import load_raw_texts
from tools.prepare_wikics import prepare_wikics


class PrepareWikiCSTest(unittest.TestCase):
    def test_keeps_node_order_in_labels_edges_and_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = root / "data.json"
            metadata = root / "metadata.json"
            graph.write_text(json.dumps({"labels": [1, 0], "links": [[1], []]}), encoding="utf-8")
            metadata.write_text(json.dumps({
                "labels": {"0": "first", "1": "second"},
                "nodes": [
                    {"title": "Page B", "label": "second", "tokens": ["one", "two"]},
                    {"title": "Page A", "label": "first", "tokens": ["three"]},
                ],
            }), encoding="utf-8")

            raw = prepare_wikics(graph, metadata, root)
            np.testing.assert_array_equal(np.load(raw / "y.npy"), [1, 0])
            np.testing.assert_array_equal(np.load(raw / "edge_index.npy"), [[0], [1]])
            np.testing.assert_array_equal(load_raw_texts(raw), ["Page B:one two", "Page A:three"])
            with self.assertRaises(FileExistsError):
                prepare_wikics(graph, metadata, root)
