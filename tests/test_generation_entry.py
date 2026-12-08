import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from data_generation import GEN_TYPES, normalize_gen_types
from dataprocess.undesirable_data import BaseUndesirableData, UndesirableDataGenerator


class GenerationEntryTest(unittest.TestCase):
    def test_dependency_imports_are_deferred(self):
        source = (
            "import sys; import data_generation; "
            "assert 'torch' not in sys.modules; "
            "import dataprocess.undesirable_data; "
            "assert not {'spacy', 'nltk', 'nlpaug'} & sys.modules.keys()"
        )
        subprocess.run(
            [sys.executable, "-B", "-c", source],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_scenario_selection_keeps_first_requested_order(self):
        self.assertEqual(normalize_gen_types(["all"]), GEN_TYPES)
        self.assertEqual(
            normalize_gen_types(["label-noise,structure noise", "label_noise"]),
            ["label_noise", "structure_noise"],
        )
        with self.assertRaisesRegex(ValueError, "Unsupported single scenario"):
            normalize_gen_types(["unknown"])

    def test_structure_noise_can_generate_with_no_text_resources(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = SimpleNamespace(
                root=root, num_node=2, num_edge=2, num_classes=2,
                texts=np.array(["a", "b"]), y=np.array([0, 1]),
                edge=SimpleNamespace(row=[0, 1], col=[1, 0]),
            )
            with patch.object(BaseUndesirableData, "_prepare_text_resources") as prepare:
                generator = UndesirableDataGenerator(
                    dataset, SimpleNamespace(edge_ratio=0.0), Mock(), prepare_text=False,
                )
                generator.noise_gen.generate_structure_noise()
                prepare.assert_not_called()
            artifact = Path(root) / "processed/noise/structure/edge_index_0.0.npy"
            np.testing.assert_array_equal(np.load(artifact), [[0, 1], [1, 0]])
