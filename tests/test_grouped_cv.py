"""Check grouped cross-validation folds and program-level scoring."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("grouped_cv", ROOT / "scripts" / "grouped_cv.py")
grouped_cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grouped_cv)


class GroupedFoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(ROOT / "data" / "Malware dataset.csv")
        cls.folds = list(grouped_cv.make_folds(cls.df, repeats=2))

    def test_every_program_tested_exactly_once_per_repeat(self):
        self.assertEqual(len(self.folds), 10)
        for repeat in (0, 1):
            tested = pd.concat([a.loc[a.partition == "test", "hash"].drop_duplicates()
                                for r, _, _, a in self.folds if r == repeat])
            self.assertEqual(len(tested), 100)
            self.assertEqual(tested.nunique(), 100)

    def test_fold_sizes_balance_and_disjointness(self):
        labels = self.df.drop_duplicates("hash").set_index("hash").classification
        seeds = set()
        for _, _, seed, assignments in self.folds:
            seeds.add(seed)
            self.assertEqual(sorted(assignments.source_row), list(self.df.index))
            self.assertTrue(assignments.groupby("hash").partition.nunique().eq(1).all())
            programs = assignments.drop_duplicates("hash").set_index("hash").partition
            for name, expected in (("train", 64), ("validation", 16), ("test", 20)):
                members = programs[programs == name].index
                self.assertEqual(len(members), expected)
                self.assertEqual(labels[members].value_counts().min(), expected // 2)
        self.assertEqual(len(seeds), 10)

    def test_repeats_differ_and_are_reproducible(self):
        first = [a for r, _, _, a in self.folds if r == 0][0]
        second = [a for r, _, _, a in self.folds if r == 1][0]
        self.assertNotEqual(set(first.loc[first.partition == "test", "hash"]),
                            set(second.loc[second.partition == "test", "hash"]))
        again = next(grouped_cv.make_folds(self.df, repeats=1))[3]
        pd.testing.assert_frame_equal(again, first)


class ProgramScoringTests(unittest.TestCase):
    def predictions(self):
        # Program a (malware): 3 of 4 rows right. Program b (benign): 1 of 4 right.
        return pd.DataFrame({"hash": ["a"] * 4 + ["b"] * 4, "label": [1] * 4 + [0] * 4,
                             "prediction": [1, 1, 1, 0, 0, 1, 1, 1]})

    def test_program_table_majority_vote(self):
        table = grouped_cv.program_table(self.predictions())
        np.testing.assert_allclose(table.row_accuracy, [0.75, 0.25])
        np.testing.assert_array_equal(table.majority_correct, [True, False])

    def test_bootstrap_intervals_bracket_point_estimates(self):
        f1_interval, accuracy_interval = grouped_cv.cluster_bootstrap(self.predictions(), draws=500)
        # Point F1: tp=3, fp=3, fn=1 -> 6/10.
        self.assertLessEqual(f1_interval[0], 0.6)
        self.assertGreaterEqual(f1_interval[1], 0.6)
        self.assertEqual(accuracy_interval, [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
