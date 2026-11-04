"""Check the single-feature separability and program scoring used by the shortcut analysis."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("shortcut", ROOT / "scripts" / "shortcut_analysis.py")
shortcut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shortcut)


class ShortcutAnalysisTests(unittest.TestCase):
    def test_separability_auc_and_constant_counts(self):
        frame = pd.DataFrame({
            "hash": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "classification": ["malware"] * 4 + ["benign"] * 4,
            # 'sep' ranks both malware programs above both benign ones; 'flat' is identical everywhere.
            "sep": [9, 9, 8, 8, 1, 1, 2, 3], "flat": [5] * 8})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "d.csv"
            frame.to_csv(path, index=False)
            table = shortcut.separability(path, ["sep", "flat"]).set_index("feature")
        self.assertEqual(table.loc["sep", "auc_strength"], 1.0)
        self.assertEqual(table.loc["sep", "programs_constant"], 3)
        self.assertEqual(table.loc["flat", "auc_strength"], 0.5)
        self.assertEqual(table.loc["flat", "programs_constant"], 4)

    def test_program_scores_majority_vote(self):
        hashes = np.array(["a", "a", "a", "b", "b", "b"])
        y = np.array([1, 1, 1, 0, 0, 0])
        self.assertEqual(shortcut.program_scores(hashes, y, np.array([1, 1, 0, 1, 1, 0])), 0.5)


if __name__ == "__main__":
    unittest.main()
