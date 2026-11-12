"""RunPod checks; TensorFlow is not required."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from malware_detection.pytorch.data import prepare_data
from malware_detection.pytorch.model import PaperTransformer
from malware_detection.pytorch.train import run_epoch

ROOT = Path(__file__).resolve().parents[2]


class TorchPipelineTests(unittest.TestCase):
    def test_attention_learning_and_checkpoint(self):
        torch.manual_seed(42)
        model = PaperTransformer()
        x, y = torch.rand(8, 33), torch.tensor([0., 1.] * 4)
        tokens = model.feature_projection(x.unsqueeze(-1)) + model.position_encoding
        _, scores = model.blocks[0].attention(tokens, tokens, tokens, average_attn_weights=False)
        self.assertEqual(tuple(scores.shape), (8, 8, 33, 33))
        torch.testing.assert_close(scores.sum(-1), torch.ones(8, 8, 33))
        before = model.feature_projection.weight.detach().clone()
        loss, _ = run_epoch(model, [(x, y)], torch.device("cpu"), torch.optim.Adam(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.feature_projection.weight))
        model.eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            torch.save({"state_dict": model.state_dict(), "model_config": model.config}, path)
            saved = torch.load(path, weights_only=True)
            restored = PaperTransformer(**saved["model_config"])
            restored.load_state_dict(saved["state_dict"])
            restored.eval()
            torch.testing.assert_close(restored(x), model(x))

    def test_all_reference_splits_and_scalers(self):
        raw = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        reference_root = ROOT / "reference_splits"
        if not reference_root.exists():
            reference_root = ROOT / "runpod-results/runs"
        for split in ("row", "hash"):
            for seed in range(42, 47):
                with self.subTest(split=split, seed=seed):
                    path = reference_root / f"paper_{split}_five/seed_{seed}/split.csv"
                    parts, scaler, features = prepare_data(ROOT / "data" / "Malware dataset.csv", split, seed, path)
                    self.assertEqual([len(p["y"]) for p in parts.values()], [64000, 16000, 20000])
                    ref = pd.read_csv(path)
                    for name, part in parts.items():
                        np.testing.assert_array_equal(part["rows"], ref.loc[ref.partition == name, "source_row"])
                    train = raw.loc[parts["train"]["rows"], features]
                    np.testing.assert_array_equal(scaler.data_min_, train.min().to_numpy())
                    np.testing.assert_array_equal(scaler.data_max_, train.max().to_numpy())
                    overlap = set(parts["train"]["hashes"]) & set(parts["test"]["hashes"])
                    self.assertEqual(len(overlap), 0 if split == "hash" else 100)

    def test_rejects_invalid_saved_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.csv"
            pd.DataFrame({"source_row": [0, 0], "hash": ["x", "x"], "partition": ["train", "test"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                prepare_data(ROOT / "data" / "Malware dataset.csv", split_file=path)

    def test_temporal_split_on_full_dataset(self):
        csv_path = ROOT / "data" / "Malware dataset.csv"
        raw = pd.read_csv(csv_path)
        parts, scaler, features = prepare_data(csv_path, "temporal")
        self.assertEqual([len(p["y"]) for p in parts.values()], [64000, 16000, 20000])
        self.assertNotIn("millisecond", features)
        self.assertEqual(len(features), 32)
        self.assertEqual(parts["train"]["x"].shape[1], 32)
        expected_ranges = {"train": (0, 639), "validation": (640, 799), "test": (800, 999)}
        for name, part in parts.items():
            with self.subTest(partition=name):
                self.assertEqual(len(set(part["hashes"])), 100)
                times = raw.loc[part["rows"]].groupby("hash").millisecond.agg(["min", "max"])
                self.assertTrue((times["min"] == expected_ranges[name][0]).all())
                self.assertTrue((times["max"] == expected_ranges[name][1]).all())
                np.testing.assert_array_equal(part["y"], raw.loc[part["rows"], "classification"].eq("malware"))
        np.testing.assert_array_equal(scaler.data_min_, raw.loc[parts["train"]["rows"], features].min().to_numpy())
        # Deterministic: the seed does not change assignments.
        other, _, _ = prepare_data(csv_path, "temporal", seed=7)
        for name in parts:
            np.testing.assert_array_equal(parts[name]["rows"], other[name]["rows"])

    def test_temporal_saved_split_round_trip_and_order_check(self):
        csv_path = ROOT / "data" / "Malware dataset.csv"
        parts, _, _ = prepare_data(csv_path, "temporal")
        assignments = pd.concat([pd.DataFrame({"source_row": p["rows"], "hash": p["hashes"], "partition": name})
                                 for name, p in parts.items()], ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.csv"
            assignments.to_csv(path, index=False)
            reloaded, _, _ = prepare_data(csv_path, "temporal", split_file=path)
            for name in parts:
                np.testing.assert_array_equal(reloaded[name]["rows"], parts[name]["rows"])
                np.testing.assert_array_equal(reloaded[name]["x"], parts[name]["x"])
            # Swapping one late test row into training breaks time order.
            first_test, first_train = assignments.index[assignments.partition == "test"][0], 0
            assignments.loc[[first_test, first_train], "partition"] = ["train", "test"]
            assignments.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "not ordered"):
                prepare_data(csv_path, "temporal", split_file=path)

    def test_temporal_split_rejects_too_few_observations(self):
        raw = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "data.csv"
            raw.groupby("hash").head(2).to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "enough observations"):
                prepare_data(csv_path, "temporal")

    def test_drop_features_removes_columns_and_rejects_unknown(self):
        csv_path = ROOT / "data" / "Malware dataset.csv"
        parts, _, features = prepare_data(csv_path, "hash", drop_features=["static_prio", "lock"])
        self.assertEqual(len(features), 31)
        self.assertNotIn("static_prio", features)
        self.assertEqual(parts["train"]["x"].shape[1], 31)
        with self.assertRaisesRegex(ValueError, "unknown features"):
            prepare_data(csv_path, "hash", drop_features=["not_a_column"])

    def test_cli_training_and_evaluation(self):
        # Small real-data subset exercises the complete CLI without a full run.
        raw = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        fixture = raw.groupby(["classification", "hash"]).head(2)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            csv_path, output = folder / "data.csv", folder / "run"
            fixture.to_csv(csv_path, index=False)
            command = [sys.executable, "-m", "malware_detection.pytorch.train", "--csv", str(csv_path),
                       "--device", "cpu", "--epochs", "1", "--output", str(output)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = json.loads((output / "metrics.json").read_text())
            p = pd.read_csv(output / "predictions.csv")
            self.assertEqual(len(p), 40)
            self.assertAlmostEqual(f1_score(p.label, p.prediction), metrics["classification_report"]["malware"]["f1-score"])
            checkpoint = torch.load(output / "best.pt", weights_only=True)
            model = PaperTransformer(**checkpoint["model_config"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            parts, _, _ = prepare_data(csv_path, split_file=output / "split.csv")
            with torch.no_grad():
                expected = model(torch.from_numpy(parts["test"]["x"])).sigmoid().numpy()
            np.testing.assert_allclose(expected, p.malware_probability, atol=1e-6)
            # Existing results must not be overwritten.
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
