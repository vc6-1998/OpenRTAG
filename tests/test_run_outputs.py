import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from parse_metrics import collect_rows, write_csv
from utils.path import atomic_output


class RunOutputTest(unittest.TestCase):
    def test_failed_write_keeps_previous_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.json"
            path.write_text("previous", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with atomic_output(path, "w", encoding="utf-8") as output:
                    output.write("partial")
                    self.assertEqual(path.read_text(encoding="utf-8"), "previous")
                    raise RuntimeError("interrupted")
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_filtered_export_keeps_each_run_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory)
            for run, scenario in enumerate(("normal", "structure_noise", "normal")):
                path = log_dir / f"{run}.metrics.json"
                path.write_text(json.dumps({
                    "meta": {"data_type": scenario, "data_name": "cora", "seed": 2025},
                    "iterations": [{"seed": 2025, "best_test": 80 + run},
                                   {"seed": 2026, "best_test": 81 + run}],
                }), encoding="utf-8")
            rows = collect_rows(log_dir, {"data_type": "normal"})
        output = io.StringIO()
        write_csv(output, rows)
        entries = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(
            [(row["metrics_file"], row["seed"], row["best_test"]) for row in entries],
            [("0.metrics.json", "2025", "80"), ("0.metrics.json", "2026", "81"),
             ("2.metrics.json", "2025", "82"), ("2.metrics.json", "2026", "83")],
        )
