"""Small real-data CLI checks, checkpoint parity, and paired-run validation."""

import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier

from malware_detection.baselines import experiments
from malware_detection.baselines.models import CLASSICAL_MODELS, MODEL_NAMES, build_neural_model
from malware_detection.baselines.train import dataset_sha256, predict_classical, select_device
from malware_detection.pytorch.data import prepare_data

ROOT = Path(__file__).resolve().parents[2]


class BaselinePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        # Two observations per hash, twenty sample hashes per class.
        hashes = raw.drop_duplicates("hash").groupby("classification").head(20)["hash"]
        cls.fixture = raw.loc[raw["hash"].isin(hashes)].groupby("hash", sort=False).head(2)
        torch.set_num_threads(1)

    def make_reference(self, folder, split="hash", seed=42):
        csv_path = folder / "data.csv"
        self.fixture.to_csv(csv_path, index=False)
        parts, _, features = prepare_data(csv_path, split=split, seed=seed)
        reference_root = folder / "reference"
        reference = reference_root / f"seed_{seed}"
        reference.mkdir(parents=True)
        # Deliberately reverse each partition to catch accidental re-splitting/reordering.
        assignments = pd.concat([
            pd.DataFrame({"source_row": p["rows"][::-1], "hash": p["hashes"][::-1], "partition": name})
            for name, p in parts.items()
        ], ignore_index=True)
        assignments.to_csv(reference / "split.csv", index=False)
        config = {"split": split, "seed": seed, "feature_columns": features,
                  "label_mapping": {"benign": 0, "malware": 1}, "dataset_sha256": dataset_sha256(csv_path)}
        (reference / "config.json").write_text(json.dumps(config))
        return csv_path, reference_root

    def run_cli(self, module, args):
        return subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, capture_output=True, text=True,
                              env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})

    def test_all_models_cli_saved_split_scaler_and_checkpoint_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path, reference_root = self.make_reference(folder)
            split_file = reference_root / "seed_42" / "split.csv"
            parts, _, features = prepare_data(csv_path, split_file=split_file)
            raw = pd.read_csv(csv_path)
            for name in MODEL_NAMES:
                with self.subTest(model=name):
                    output = folder / name
                    args = ["--model", name, "--csv", str(csv_path), "--split-file", str(split_file),
                            "--device", "cpu", "--epochs", "1", "--batch-size", "16", "--output", str(output)]
                    result = self.run_cli("malware_detection.baselines.train", args)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    config = json.loads((output / "config.json").read_text())
                    self.assertEqual(config["dataset_sha256"], dataset_sha256(csv_path))
                    self.assertEqual(config["training_partitions"], ["train"])
                    self.assertTrue((output / "environment.txt").is_file())
                    saved_split = pd.read_csv(output / "split.csv")
                    pd.testing.assert_frame_equal(saved_split, pd.read_csv(split_file))
                    self.assertFalse(set(parts["train"]["hashes"]) & set(parts["test"]["hashes"]))
                    with (output / "preprocessing.pkl").open("rb") as stream:
                        preprocessing = pickle.load(stream)
                    train = raw.loc[parts["train"]["rows"], features]
                    np.testing.assert_array_equal(preprocessing["scaler"].data_min_, train.min().to_numpy())
                    np.testing.assert_array_equal(preprocessing["scaler"].data_max_, train.max().to_numpy())
                    self.assertEqual(preprocessing["feature_columns"], features)
                    metrics = json.loads((output / "metrics.json").read_text())
                    predictions = pd.read_csv(output / "predictions.csv")
                    np.testing.assert_array_equal(predictions.source_row, parts["test"]["rows"])
                    self.assertAlmostEqual(f1_score(predictions.label, predictions.prediction, zero_division=0),
                                           metrics["classification_report"]["malware"]["f1-score"])
                    if name in CLASSICAL_MODELS:
                        with (output / "best.pkl").open("rb") as stream:
                            model = pickle.load(stream)
                        expected = (model.decision_function(parts["test"]["x"]) if name == "svm" else
                                    model.predict_proba(parts["test"]["x"])[:, list(model.classes_).index(1)])
                        expected_prediction = model.predict(parts["test"]["x"])
                        self.assertFalse((output / "history.csv").exists())
                    else:
                        checkpoint = torch.load(output / "best.pt", weights_only=True)
                        model = build_neural_model(name, **checkpoint["model_config"])
                        model.load_state_dict(checkpoint["state_dict"])
                        model.eval()
                        with torch.no_grad():
                            expected = model(torch.from_numpy(parts["test"]["x"])).sigmoid().numpy()
                        expected_prediction = (expected >= metrics["threshold"]).astype(int)
                        history = pd.read_csv(output / "history.csv")
                        self.assertEqual(len(history), 1)
                        self.assertEqual(checkpoint["epoch"], int(history.val_loss.idxmin()))
                    score_column = "malware_decision_score" if name == "svm" else "malware_probability"
                    np.testing.assert_allclose(expected, predictions[score_column], atol=1e-6)
                    np.testing.assert_array_equal(predictions.prediction, expected_prediction)
                    if name == "svm":
                        self.assertNotIn("malware_probability", predictions.columns)
                        self.assertEqual(metrics["threshold"], 0.0)
                        self.assertFalse(model.probability)
                    if name == "rf":
                        original = (output / "metrics.json").read_bytes()
                        rerun = self.run_cli("malware_detection.baselines.train", args)
                        self.assertNotEqual(rerun.returncode, 0)
                        self.assertIn("refusing to overwrite", rerun.stderr)
                        self.assertEqual(original, (output / "metrics.json").read_bytes())

    def test_knn_temporal_split_cli(self):
        raw = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        hashes = raw.drop_duplicates("hash").groupby("classification").head(3)["hash"]
        fixture = raw.loc[raw["hash"].isin(hashes)].groupby("hash", sort=False).head(25)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path, output = folder / "data.csv", folder / "knn"
            fixture.to_csv(csv_path, index=False)
            result = self.run_cli("malware_detection.baselines.train", [
                "--model", "knn", "--csv", str(csv_path), "--split", "temporal", "--output", str(output)])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output / "config.json").read_text())
            self.assertNotIn("millisecond", config["feature_columns"])
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["split"], "temporal")
            split = pd.read_csv(output / "split.csv")
            # 25 observations per hash: 16 train, 4 validation, 5 test.
            counts = split.groupby(["hash", "partition"]).size().unstack()
            self.assertTrue((counts[["train", "validation", "test"]] == [16, 4, 5]).all().all())
            predictions = pd.read_csv(output / "predictions.csv")
            self.assertEqual(len(predictions), 30)
            self.assertTrue(set(predictions.malware_probability) <= {0.0, 1.0})

    def test_paired_experiment_cli_and_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path, reference_root = self.make_reference(folder, split="row")
            output = folder / "experiments"
            result = self.run_cli("malware_detection.baselines.experiments", [
                "--models", "rf", "cnn", "--csv", str(csv_path), "--split", "row",
                "--reference-root", str(reference_root), "--output-root", str(output),
                "--runs", "1", "--epochs", "1", "--device", "cpu",
            ])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((output / "summary.json").read_text())
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["completed_runs"], 2)
            self.assertEqual(set(summary["models"]), {"rf", "cnn"})
            self.assertEqual(summary["paper_reported"]["rf"]["f1_mean"], 0.790)
            self.assertEqual(summary["reference_transformer"]["available_runs"], 0)
            self.assertIsNone(summary["reference_transformer"]["malware_f1_mean"])
            for name in ("rf", "cnn"):
                self.assertIsNone(summary["models"][name]["malware_f1_sample_std"])
                pd.testing.assert_frame_equal(pd.read_csv(output / name / "seed_42" / "split.csv"),
                                              pd.read_csv(reference_root / "seed_42" / "split.csv"))
            self.assertEqual(len(pd.read_csv(output / "results.csv")), 2)
            self.assertEqual(len(pd.read_csv(output / "summary.csv")), 2)

    def test_all_references_validated_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path, reference_root = self.make_reference(folder)
            output = folder / "experiments"
            args = ["--models", "rf", "--csv", str(csv_path), "--reference-root", str(reference_root),
                    "--output-root", str(output), "--runs", "2"]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiments.main(args)
            self.assertFalse(output.exists())
            config_path = reference_root / "seed_42" / "config.json"
            config = json.loads(config_path.read_text())
            config["dataset_sha256"] = "wrong"
            config_path.write_text(json.dumps(config))
            args[-1] = "1"
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiments.main(args)
            self.assertFalse(output.exists())
            config["dataset_sha256"] = dataset_sha256(csv_path)
            config_path.write_text(json.dumps(config))
            split_path = reference_root / "seed_42" / "split.csv"
            assignments = pd.read_csv(split_path)
            assignments.loc[0, "hash"] = "tampered"
            assignments.to_csv(split_path, index=False)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiments.main(args)
            self.assertFalse(output.exists())

    def test_partial_summary_keeps_only_completed_measurements(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path, reference_root = self.make_reference(folder)
            output = folder / "experiments"

            # A deliberately synthetic metric fixture tests paired subtraction only.
            (reference_root / "seed_42" / "metrics.json").write_text(json.dumps({
                "split": "hash", "unit": "row",
                "classification_report": {"accuracy": 0.65, "malware": {"f1-score": 0.60}},
            }))

            def fake_run(command, **kwargs):
                if command[command.index("--model") + 1] == "gb":
                    raise subprocess.CalledProcessError(1, command)
                destination = Path(command[command.index("--output") + 1])
                destination.mkdir(parents=True)
                report = {"accuracy": 0.5, "malware": {"precision": 0.4, "recall": 0.6, "f1-score": 0.48},
                          "macro avg": {"f1-score": 0.49}}
                (destination / "metrics.json").write_text(json.dumps({"classification_report": report}))

            with mock.patch.object(experiments.subprocess, "run", side_effect=fake_run), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
                experiments.main(["--models", "rf", "gb", "--csv", str(csv_path), "--runs", "1",
                                  "--reference-root", str(reference_root), "--output-root", str(output)])
            summary = json.loads((output / "summary.json").read_text())
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["completed_runs"], 1)
            self.assertEqual(set(summary["models"]), {"rf"})
            self.assertAlmostEqual(summary["models"]["rf"]["malware_f1_mean"], 0.48)
            self.assertEqual(summary["reference_transformer"]["available_runs"], 1)
            self.assertAlmostEqual(summary["reference_transformer"]["malware_f1_mean"], 0.60)
            self.assertAlmostEqual(summary["models"]["rf"]["malware_f1_minus_reference_transformer_mean"], -0.12)
            self.assertEqual(summary["models"]["rf"]["paired_reference_runs"], 1)
            self.assertEqual(len(pd.read_csv(output / "results.csv")), 1)

    def test_classical_gpu_requests_rejected(self):
        for name in CLASSICAL_MODELS:
            with self.subTest(model=name):
                with self.assertRaisesRegex(ValueError, "CPU-only"):
                    select_device(name, "cuda")
                with self.assertRaisesRegex(ValueError, "CPU-only"):
                    select_device(name, "auto", require_gpu=True)
                self.assertEqual(select_device(name).type, "cpu")

    def test_random_forest_probability_tie_preserves_estimator_prediction(self):
        model = RandomForestClassifier(n_estimators=1, bootstrap=False, random_state=42)
        x = np.zeros((2, 33), dtype=np.float32)
        model.fit(x, np.array([0, 1]))
        scores, prediction = predict_classical(model, "rf", x)
        np.testing.assert_array_equal(scores, [0.5, 0.5])
        np.testing.assert_array_equal(prediction, [0, 0])


if __name__ == "__main__":
    unittest.main()
