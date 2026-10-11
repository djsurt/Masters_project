"""Checks for leakage, architecture behavior, learning, and saved-model reuse."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from malware_detection.tensorflow.model import build_model
from malware_detection.tensorflow.train import PROJECT_DIR, prepare_data


class TransformerTests(unittest.TestCase):
    def test_single_token_attention_and_finite_weight_update(self):
        keras.utils.set_random_seed(42)
        model = build_model()
        x = np.random.default_rng(42).random((8, 33), dtype=np.float32)
        y = np.array([0, 1] * 4, dtype=np.float32)
        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(model.count_params(), 70625)
        self.assertEqual(model.get_layer("single_token").output.shape, (None, 1, 32))
        token_model = keras.Model(model.input, model.get_layer("single_token").output)
        token = token_model(x)
        _, attention_scores = model.get_layer("encoder_1_attention")(
            token, token, return_attention_scores=True
        )
        self.assertEqual(tuple(attention_scores.shape), (8, 8, 1, 1))
        np.testing.assert_allclose(attention_scores.numpy(), 1.0)
        before = model.get_layer("input_projection").get_weights()[0].copy()
        metrics = model.train_on_batch(x, y, return_dict=True)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertFalse(np.array_equal(before, model.get_layer("input_projection").get_weights()[0]))
        self.assertTrue(np.isfinite(model(x, training=False).numpy()).all())

    def test_save_reload_preserves_predictions(self):
        model = build_model()
        x = np.random.default_rng(7).random((4, 33), dtype=np.float32)
        model.train_on_batch(x, np.array([0, 1, 0, 1], dtype=np.float32))
        expected = model(x, training=False).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            model.save(path)
            restored = keras.models.load_model(path)
            np.testing.assert_allclose(restored(x, training=False).numpy(), expected, atol=1e-6)

    def test_hash_split_and_training_only_scaler(self):
        parts, scaler, features = prepare_data(PROJECT_DIR / "data" / "Malware dataset.csv")
        self.assertEqual(len(features), 33)
        self.assertNotIn("hash", features)
        self.assertNotIn("classification", features)
        self.assertEqual([len(parts[n]["y"]) for n in parts], [64000, 16000, 20000])
        groups = [set(p["hashes"]) for p in parts.values()]
        self.assertEqual([len(g) for g in groups], [64, 16, 20])
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(groups[i] & groups[j])
        for p in parts.values():
            self.assertEqual(p["y"].mean(), 0.5)
        self.assertEqual(scaler.n_samples_seen_, 64000)
        import pandas as pd
        raw = pd.read_csv(PROJECT_DIR / "data" / "Malware dataset.csv")
        train = raw.loc[parts["train"]["rows"], features]
        np.testing.assert_allclose(scaler.data_min_, train.min().to_numpy())
        np.testing.assert_allclose(scaler.data_max_, train.max().to_numpy())


if __name__ == "__main__":
    unittest.main()
