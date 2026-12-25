import importlib.util
import unittest
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[2] / "android_baseline" / "scripts" / "15_early_detection.py"
spec = importlib.util.spec_from_file_location("early_detection", PATH)
ed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ed)


class EarlyDetectionTest(unittest.TestCase):
    def test_prefix_votes_stay_inside_each_app(self):
        pred, starts = np.array([1, 0, 1, 0, 1]), np.array([0, 3])
        np.testing.assert_array_equal(ed.prefix_votes(pred, starts, np.array([2, 1])), [1, 0])
        np.testing.assert_array_equal(ed.prefix_votes(pred, starts, np.array([3, 2])), [2, 1])

    def test_ties_count_as_malware(self):
        got = ed.is_correct(np.array([1, 1, 0]), np.array([2, 2, 2]), np.array([1, 0, 0]))
        np.testing.assert_array_equal(got, [1, 0, 1])

    def test_reach_requires_staying_within_tolerance(self):
        curves = np.array([[.97, .90, .965, .97], [.97, .97, .97, .97], [.5, .6, .7, .97]])
        np.testing.assert_array_equal(ed.reach(curves, 0.01), [2, 0, 3])


if __name__ == "__main__":
    unittest.main()
