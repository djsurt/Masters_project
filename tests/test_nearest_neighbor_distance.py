"""Check the nearest-neighbour distance analysis on hand-built partitions."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nn_distance", ROOT / "scripts" / "nearest_neighbor_distance.py")
nn_distance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nn_distance)


def part(x, y, hashes):
    return {"x": np.asarray(x, dtype=np.float32), "y": np.asarray(y, dtype=np.float32),
            "rows": np.arange(len(y)), "hashes": np.asarray(hashes)}


class NearestNeighborDistanceTests(unittest.TestCase):
    def test_same_and_other_hash_distances(self):
        train = part([[0, 0], [3, 0], [10, 0]], [1, 0, 1], ["a", "b", "c"])
        # Test row of "a" sits on a copy of a training row of "a"; nearest other hash is "b" (benign).
        # Test row of "d" (malware, unseen) is nearest to "c" (malware).
        test = part([[0, 0], [9, 0]], [1, 1], ["a", "d"])
        rows = nn_distance.test_row_distances({"train": train, "test": test})
        np.testing.assert_allclose(rows.d_same, [0, np.inf])
        np.testing.assert_allclose(rows.d_other, [3, 1])
        np.testing.assert_allclose(rows.d_nn, [0, 1])
        np.testing.assert_array_equal(rows.nn_same_hash, [True, False])
        np.testing.assert_array_equal(rows.other_label_match, [False, True])
        summary = nn_distance.summarize(rows, "row", 42)
        self.assertEqual(summary["frac_exact_copy_in_train"], 0.5)
        self.assertEqual(summary["frac_nn_same_hash"], 0.5)
        # Row 1: same-hash neighbour gives the right label. Row 2: cross-hash neighbour also right.
        self.assertEqual(summary["frac_nn_label_match"], 1.0)
        self.assertEqual(summary["frac_other_hash_label_match"], 0.5)

    def test_drop_time_removes_only_millisecond(self):
        parts = {"train": part([[1, 2, 3]], [0], ["a"])}
        dropped = nn_distance.drop_time(parts, ["x", "millisecond", "z"])
        np.testing.assert_array_equal(dropped["train"]["x"], [[1, 3]])


if __name__ == "__main__":
    unittest.main()
