import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix

from config.load_config import load_conf
from dataprocess import load_data as load_data_module
from dataprocess.scenarios import (
    data_type_has_component,
    parse_composite_data_type,
    parse_data_type,
    parse_single_data_type,
)


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


class _Dataset:
    def __init__(self):
        self.num_node = 4
        self.num_edge = 6
        self.num_classes = 2
        self.num_features = 2
        self.x = torch.zeros((4, 2), dtype=torch.float)
        self.y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        self.texts = np.array(["clean-0", "clean-1", "clean-2", "clean-3"])
        self.edge = SimpleNamespace(
            row=torch.tensor([0, 1, 2], dtype=torch.long),
            col=torch.tensor([1, 2, 3], dtype=torch.long),
        )
        data = np.ones(3)
        self.adj = csr_matrix((data, (self.edge.row, self.edge.col)), shape=(4, 4))
        self.graph = nx.from_numpy_array(self.adj.todense())
        self.train_idx = np.array([0, 1], dtype=np.int64)
        self.val_idx = np.array([2], dtype=np.int64)
        self.test_idx = np.array([3], dtype=np.int64)
        self.keep_nodes = torch.arange(4)
        self.processed_file_paths = ["fake.graph"]


class CompositeScenarioTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.scenario_root = Path(self.temp_dir.name)
        processed = self.scenario_root / "cora" / "processed"
        (processed / "sparsity" / "text").mkdir(parents=True)
        (processed / "sparsity" / "structure").mkdir(parents=True)
        (processed / "imbalance" / "label").mkdir(parents=True)

        np.save(processed / "x.npy", np.arange(8).reshape(4, 2))
        np.save(
            processed / "sparsity" / "text" / "x_0.4_0.8.npy",
            np.arange(8, 16).reshape(4, 2),
        )
        np.save(
            processed / "sparsity" / "text" / "x_text_0.4_0.8.npy",
            np.array(["sparse-0", "sparse-1", "sparse-2", "sparse-3"]),
        )
        np.save(
            processed / "sparsity" / "structure" / "edge_index_0.4.npy",
            np.array([[0, 2], [1, 3]], dtype=np.int64),
        )
        np.save(
            processed / "imbalance" / "label" / "label_mask_0.4.npy",
            np.array([1, 0, 1, 1], dtype=np.int64),
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_scenario_parsing_and_validation(self):
        self.assertEqual(
            parse_single_data_type("text_sparsity"),
            ("text", "sparsity"),
        )
        self.assertEqual(
            parse_composite_data_type("text_sparsity__structure_noise"),
            ["text_sparsity", "structure_noise"],
        )
        self.assertEqual(parse_data_type("normal"), [])
        self.assertTrue(
            data_type_has_component(
                "text_sparsity__label_imbalance",
                "label_imbalance",
            )
        )

        with self.assertRaisesRegex(ValueError, "exactly 2 components"):
            parse_composite_data_type(
                "text_sparsity__structure_noise__label_imbalance"
            )
        with self.assertRaisesRegex(ValueError, "distinct modalities"):
            parse_composite_data_type("text_sparsity__text_noise")
        with self.assertRaisesRegex(ValueError, "Unsupported single scenario"):
            parse_data_type("unknown_scenario")

    @patch("dataprocess.load_data.UnDirDataset", side_effect=lambda *args, **kwargs: _Dataset())
    def test_composite_load_reuses_text_and_structure_artifacts(self, _dataset_cls):
        dataset = load_data_module.load_data(
            data_root=self.scenario_root,
            data_name="cora",
            data_type="structure_sparsity__text_sparsity",
            node_ratio=0.4,
            edge_ratio=0.4,
            modify_ratio=0.8,
            need_graph=False,
        )

        self.assertTrue(
            torch.equal(
                dataset.x,
                torch.tensor(np.arange(8, 16).reshape(4, 2), dtype=torch.float),
            )
        )
        self.assertTrue(
            np.array_equal(
                dataset.texts,
                np.array(["sparse-0", "sparse-1", "sparse-2", "sparse-3"]),
            )
        )
        self.assertTrue(torch.equal(dataset.edge.row, torch.tensor([0, 1, 2, 3])))
        self.assertTrue(torch.equal(dataset.edge.col, torch.tensor([1, 0, 3, 2])))
        self.assertEqual(
            dataset.applied_component_data_types,
            ["text_sparsity", "structure_sparsity"],
        )

    @patch("dataprocess.load_data.UnDirDataset", side_effect=lambda *args, **kwargs: _Dataset())
    def test_label_component_runs_after_text_and_preserves_split_arrays(
        self,
        _dataset_cls,
    ):
        np.random.seed(2025)
        dataset = load_data_module.load_data(
            data_root=self.scenario_root,
            data_name="cora",
            data_type="label_imbalance__text_sparsity",
            node_ratio=0.4,
            edge_ratio=0.4,
            modify_ratio=0.8,
            need_graph=False,
        )

        self.assertEqual(dataset.num_node, 3)
        self.assertEqual(dataset.texts, ["sparse-0", "sparse-2", "sparse-3"])
        self.assertTrue(
            torch.equal(
                dataset.x,
                torch.tensor([[8, 9], [12, 13], [14, 15]], dtype=torch.float),
            )
        )
        self.assertEqual(
            dataset.applied_component_data_types,
            ["text_sparsity", "label_imbalance"],
        )
        self.assertTrue(
            all(
                isinstance(indices, np.ndarray)
                for indices in (dataset.train_idx, dataset.val_idx, dataset.test_idx)
            )
        )

    def test_composite_config_falls_back_to_component_config(self):
        logger = _Logger()
        config = load_conf(
            task="node_classification",
            imbtype="text_sparsity__structure_sparsity",
            algorithm="base",
            data_name="cora",
            logger=logger,
        )

        self.assertEqual(config.algorithm, "BaseModel")
        self.assertEqual(config.config_source_data_type, "text_sparsity")
        self.assertTrue(
            any(
                message.startswith("Composite config fallback:")
                for message in logger.messages
            )
        )

    @patch("dataprocess.load_data.UnDirDataset", side_effect=lambda *args, **kwargs: _Dataset())
    def test_text_embeddings_use_the_exact_ratios_in_the_source_filename(self, _dataset_cls):
        text_dir = self.scenario_root / "cora" / "processed" / "sparsity" / "text"
        np.save(text_dir / "x_0.42_0.85.npy", np.full((4, 2), 42))
        np.save(text_dir / "x_text_0.42_0.85.npy", np.array(["precise"] * 4))
        dataset = load_data_module.load_data(
            data_root=self.scenario_root,
            data_name="cora",
            data_type="text_sparsity",
            node_ratio=0.42,
            modify_ratio=0.85,
        )
        self.assertTrue(torch.all(dataset.x == 42))
        self.assertEqual(dataset.texts.tolist(), ["precise"] * 4)

    @patch("dataprocess.load_data.UnDirDataset", side_effect=lambda *args, **kwargs: _Dataset())
    def test_rejects_embeddings_that_do_not_match_the_node_count(self, _dataset_cls):
        np.save(self.scenario_root / "cora" / "processed" / "x.npy", np.zeros((3, 2)))
        with self.assertRaisesRegex(ValueError, r"x\.npy: expected a feature matrix with 4 rows"):
            load_data_module.load_data(
                data_root=self.scenario_root,
                data_name="cora",
                data_type="normal",
            )


if __name__ == "__main__":
    unittest.main()
