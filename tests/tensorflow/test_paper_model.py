"""Behavioral checks for feature-level attention and saved model reuse."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

from malware_detection.tensorflow.paper_model import build_paper_model


class PaperModelTests(unittest.TestCase):
    def test_attention_sees_multiple_feature_tokens(self):
        model = build_paper_model()
        self.assertEqual(model.input_shape, (None, 33))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(model.get_layer("feature_tokens").output.shape, (None, 33, 1))
        self.assertEqual(model.get_layer("feature_positions").output.shape, (None, 33, 32))
        tokens = keras.Model(model.input, model.get_layer("feature_positions").output)(
            np.random.default_rng(42).random((2, 33), dtype=np.float32)
        )
        _, scores = model.get_layer("encoder_1_attention")(
            tokens, tokens, return_attention_scores=True
        )
        self.assertEqual(tuple(scores.shape), (2, 8, 33, 33))
        np.testing.assert_allclose(scores.numpy().sum(axis=-1), 1.0, atol=1e-6)
        self.assertGreater(float(np.std(scores.numpy())), 0.0)

    def test_saved_model_reloads_with_same_predictions(self):
        model = build_paper_model()
        x = np.random.default_rng(7).random((3, 33), dtype=np.float32)
        expected = model(x, training=False).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.keras"
            model.save(path)
            reloaded = keras.models.load_model(path)
            np.testing.assert_allclose(reloaded(x, training=False).numpy(), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
