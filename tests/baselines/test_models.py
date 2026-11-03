"""Check baseline learning, shapes, persistence, and dependency boundaries."""

import io
import pickle
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_blobs
from torch import nn

from malware_detection.baselines.models import (
    CLASSICAL_MODELS, NEURAL_MODELS, build_classical_model, build_neural_model,
)

ROOT = Path(__file__).resolve().parents[2]


class ClassicalBaselineTests(unittest.TestCase):
    def test_fit_predict_and_restore_each_model(self):
        x, y = make_blobs(n_samples=80, centers=2, n_features=33, random_state=42)
        for name in CLASSICAL_MODELS:
            with self.subTest(model=name):
                model = build_classical_model(name, seed=42).fit(x[:64], y[:64])
                predicted = model.predict(x[64:])
                self.assertGreaterEqual(np.mean(predicted == y[64:]), 0.95)
                restored = pickle.loads(pickle.dumps(model))
                np.testing.assert_array_equal(restored.predict(x[64:]), predicted)
                again = build_classical_model(name, seed=42).fit(x[:64], y[:64])
                np.testing.assert_array_equal(again.predict(x[64:]), predicted)

    def test_svm_margin_and_paper_defaults(self):
        x, y = make_blobs(n_samples=40, centers=2, n_features=33, random_state=42)
        model = build_classical_model("svm").fit(x, y)
        self.assertEqual(model.kernel, "rbf")
        self.assertEqual(model.C, 1.0)
        self.assertEqual(model.gamma, "scale")
        self.assertFalse(model.probability)
        np.testing.assert_array_equal(model.decision_function(x) >= 0, model.predict(x))
        self.assertFalse(hasattr(model, "predict_proba"))
        rf = build_classical_model("rf", seed=7, n_jobs=2)
        self.assertEqual((rf.n_estimators, rf.max_features, rf.random_state, rf.n_jobs),
                         (100, "sqrt", 7, 2))
        gb = build_classical_model("gb")
        self.assertEqual((gb.loss, gb.learning_rate, gb.n_estimators, gb.max_depth),
                         ("log_loss", 0.1, 100, 3))

    def test_knn_is_single_neighbour_lookup(self):
        x, y = make_blobs(n_samples=60, centers=2, n_features=33, random_state=0)
        knn = build_classical_model("knn", n_jobs=2).fit(x, y)
        self.assertEqual((knn.n_neighbors, knn.p, knn.n_jobs), (1, 2, 2))
        # Every training row is its own nearest neighbour, so it is reproduced exactly.
        np.testing.assert_array_equal(knn.predict(x), y)
        # A query copies the label of the closest stored row, even against the class majority.
        stored = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [1.0, 1.0]])
        labels = np.array([0, 0, 0, 1])
        lookup = build_classical_model("knn").fit(stored, labels)
        np.testing.assert_array_equal(lookup.predict([[0.9, 0.9], [0.15, 0.0]]), [1, 0])
        np.testing.assert_array_equal(lookup.predict_proba([[0.9, 0.9]]), [[0.0, 1.0]])

    def test_classical_models_do_not_import_deep_learning_frameworks(self):
        program = (
            "import sys; from malware_detection.baselines import build_classical_model; "
            "[build_classical_model(name) for name in ('rf', 'gb', 'svm', 'knn')]; "
            "assert 'torch' not in sys.modules; assert 'tensorflow' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", program], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class NeuralBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_gradient_learning_and_checkpoint_round_trip(self):
        # A small learnable problem makes an optimizer or recurrent wiring
        # failure visible without requiring the full malware dataset.
        x = torch.cat([torch.zeros(8, 33), torch.ones(8, 33)])
        y = torch.tensor([0.] * 8 + [1.] * 8)
        for name in NEURAL_MODELS:
            with self.subTest(model=name):
                torch.manual_seed(42)
                model = build_neural_model(name)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                loss_fn = nn.BCEWithLogitsLoss()
                model.eval()
                initial_loss = loss_fn(model(x), y).item()
                model.train()
                for _ in range(12):
                    optimizer.zero_grad()
                    logits = model(x)
                    self.assertEqual(tuple(logits.shape), (16,))
                    loss = loss_fn(logits, y)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                    feature_weights = model.conv1.weight if name == "cnn" else model.lstm.weight_ih_l0
                    self.assertGreater(feature_weights.grad.abs().sum().item(), 0)
                    optimizer.step()
                model.eval()
                self.assertLess(loss_fn(model(x), y).item(), initial_loss * 0.8)
                torch.testing.assert_close(model(x), model(x.unsqueeze(-1)))
                self.assertEqual(tuple(model(x[:1]).shape), (1,))
                checkpoint = io.BytesIO()
                torch.save({"model_config": model.config, "state_dict": model.state_dict()}, checkpoint)
                checkpoint.seek(0)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                restored = build_neural_model(name, **saved["model_config"])
                restored.load_state_dict(saved["state_dict"])
                restored.eval()
                torch.testing.assert_close(restored(x), model(x))

    def test_invalid_shapes_and_configuration(self):
        for name in NEURAL_MODELS:
            model = build_neural_model(name)
            for shape in ((33,), (2, 32), (2, 1, 33), (2, 33, 2)):
                with self.subTest(model=name, shape=shape):
                    with self.assertRaisesRegex(ValueError, "Expected input"):
                        model(torch.zeros(shape))
        with self.assertRaisesRegex(ValueError, "num_features"):
            build_neural_model("cnn", num_features=5)
        with self.assertRaisesRegex(ValueError, "num_features"):
            build_neural_model("lstm", num_features=0)
        with self.assertRaisesRegex(ValueError, "dropout"):
            build_neural_model("lstm", dropout=1)
        with self.assertRaisesRegex(ValueError, "Unknown neural"):
            build_neural_model("rf")
        with self.assertRaisesRegex(ValueError, "Unknown classical"):
            build_classical_model("cnn")


if __name__ == "__main__":
    unittest.main()
