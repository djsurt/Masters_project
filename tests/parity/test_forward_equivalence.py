"""Optional cross-framework forward-equivalence test (requires TensorFlow)."""

import importlib.util
import unittest

import numpy as np
import torch

from malware_detection.pytorch.model import PaperTransformer


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "Optional TensorFlow parity check")
class TorchParityTests(unittest.TestCase):
    def test_identical_weights_produce_matching_probabilities(self):
        from malware_detection.tensorflow.paper_model import build_paper_model

        tf_model = build_paper_model()
        model = PaperTransformer().eval()

        def copy_dense(target, source):
            weight, bias = source.get_weights()
            target.weight.copy_(torch.from_numpy(weight.T.copy()))
            target.bias.copy_(torch.from_numpy(bias))

        with torch.no_grad():
            copy_dense(model.feature_projection, tf_model.get_layer("feature_projection"))
            copy_dense(model.classifier, tf_model.get_layer("malware_probability"))
            for i, block in enumerate(model.blocks, 1):
                prefix = f"encoder_{i}"
                weights = tf_model.get_layer(f"{prefix}_attention").get_weights()
                kernels = [weights[j].reshape(32, 32).T for j in (0, 2, 4)]
                biases = [weights[j].reshape(32) for j in (1, 3, 5)]
                block.attention.in_proj_weight.copy_(torch.from_numpy(np.concatenate(kernels)))
                block.attention.in_proj_bias.copy_(torch.from_numpy(np.concatenate(biases)))
                block.attention.out_proj.weight.copy_(torch.from_numpy(weights[6].reshape(32, 32).T.copy()))
                block.attention.out_proj.bias.copy_(torch.from_numpy(weights[7]))
                for suffix in ("attention_norm", "ff_norm"):
                    gamma, beta = tf_model.get_layer(f"{prefix}_{suffix}").get_weights()
                    getattr(block, suffix).weight.copy_(torch.from_numpy(gamma))
                    getattr(block, suffix).bias.copy_(torch.from_numpy(beta))
                copy_dense(block.ff_hidden, tf_model.get_layer(f"{prefix}_ff_hidden"))
                copy_dense(block.ff_output, tf_model.get_layer(f"{prefix}_ff_output"))
            self.assertEqual(sum(p.numel() for p in model.parameters()), tf_model.count_params())
            x = np.random.default_rng(42).normal(size=(8, 33)).astype(np.float32)
            expected = tf_model(x, training=False).numpy().ravel()
            actual = model(torch.from_numpy(x)).sigmoid().numpy()
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
