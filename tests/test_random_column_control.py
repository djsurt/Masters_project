import importlib.util
import unittest
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "random_column_control", Path(__file__).resolve().parents[1] / "scripts" / "random_column_control.py")
rcc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rcc)


class FeatureUnitsTest(unittest.TestCase):
    def test_constants_removed_and_identical_columns_grouped(self):
        df = pd.DataFrame({"hash": list("aabb"), "classification": ["malware"] * 2 + ["benign"] * 2,
                           "millisecond": [0, 1, 0, 1], "const": [7] * 4, "a": [1, 2, 3, 4],
                           "a_copy": [1, 2, 3, 4], "b": [4, 3, 2, 2]})
        constant, units = rcc.feature_units(df)
        self.assertEqual(constant, ["const"])
        self.assertEqual(units, [("a", "a_copy"), ("b",)])


if __name__ == "__main__":
    unittest.main()
