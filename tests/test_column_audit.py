import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import column_audit  # noqa: E402


class ColumnAuditTests(unittest.TestCase):
    def test_label_runs(self):
        self.assertEqual(column_audit.label_runs(np.array([1, 1, 0, 0, 1])), 3)
        self.assertEqual(column_audit.label_runs(np.array([0, 0, 0])), 1)

    def test_identical_groups(self):
        df = pd.DataFrame({"a": [1, 2], "b": [1, 2], "c": [0, 0], "d": [0, 0], "e": [5, 6]})
        self.assertEqual(column_audit.identical_groups(df, list(df.columns)), [["a", "b"], ["c", "d"]])

    def test_recording_order_detects_separated_classes(self):
        programs = [f"p{i}" for i in range(20)]
        df = pd.DataFrame({"hash": programs, "static_prio": range(20),
                           "classification": ["malware"] * 10 + ["benign"] * 10})
        result = column_audit.recording_order(df, permutations=2000)
        self.assertEqual(result["observed_runs"], 2)
        self.assertLess(result["p_value_at_most_observed"], 0.01)


if __name__ == "__main__":
    unittest.main()
