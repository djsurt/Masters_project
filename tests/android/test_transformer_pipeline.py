"""Android Transformer pipeline: fold roles, per-app cap, learning-curve subsets, scaling, and a tiny end-to-end run.

Runs on synthetic data, so it needs neither the 3 GB feature cache nor the Parquet files. The real folds are
checked against LightGBM's stored folds by `12_transformer.py folds` itself.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("android_t", ROOT / "android_baseline" / "scripts" / "12_transformer.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


def synthetic_sample(n_apps=60, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for a in range(n_apps):
        n = int(rng.integers(20, 120))
        label = "malware" if a % 3 else "benign"
        parts.append(pd.DataFrame({"app_id": f"app{a:03d}", "label": label, "group_key": f"g{a:03d}",
                                   "pid": rng.integers(1, 5, n), "row_idx": np.arange(n)}))
    s = pd.concat(parts, ignore_index=True)
    s["row_id"] = s["app_id"] + ":" + s["row_idx"].astype(str)
    y = (s["label"] == "malware").to_numpy()
    X = rng.normal(size=(len(s), 6)).astype(np.float32)
    X[:, 0] += 2 * y                      # one informative column
    X[:, 1] = 1e11 * rng.random(len(s))   # address-like magnitude
    X[:, 2] = 5.0                         # constant column
    return s, X


class CapAndCurveTests(unittest.TestCase):
    def setUp(self):
        self.s, _ = synthetic_sample()

    def test_cap_limits_rows_and_keeps_small_apps_whole(self):
        mask = t.cap_subset(self.s, 50)
        per_app = pd.Series(mask).groupby(self.s.app_id.to_numpy()).sum()
        sizes = self.s.groupby("app_id").size()
        self.assertTrue((per_app == np.minimum(sizes, 50)).all())
        self.assertTrue((t.cap_subset(self.s, 50) == mask).all(), "cap must be deterministic")

    def test_learning_curve_subsets_are_nested_and_stratified(self):
        apps = sorted(self.s.app_id.unique())
        label = dict(zip(self.s.app_id, (self.s.label == "malware").astype(int)))
        small, large = (t.learning_curve_apps(set(apps), label, n, fold=1) for n in (12, 30))
        self.assertEqual((len(small), len(large)), (12, 30))
        self.assertTrue(small <= large)
        self.assertEqual(sum(label[a] for a in small), 8)   # 2/3 malware, as in the pool
        self.assertEqual(t.learning_curve_apps(set(apps), label, 999, 1), set(apps))


class FoldTests(unittest.TestCase):
    def test_group_roles_are_app_disjoint_and_cover_every_row(self):
        s, _ = synthetic_sample()
        roles = t.make_roles(s, "group")
        self.assertEqual(roles.shape, (5, len(s)))
        tested = np.zeros(len(s), int)
        for r in roles:
            sets = [set(s.app_id[r == k]) for k in (0, 1, 2)]
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            tested += r == 2
        self.assertTrue((tested == 1).all(), "every row is tested exactly once")

    def test_row_roles_test_every_row_once(self):
        s, _ = synthetic_sample()
        self.assertTrue(((t.make_roles(s, "row") == 2).sum(axis=0) == 1).all())

    def test_default_feature_set_matches_lightgbm(self):
        feats = json.loads((ROOT / "android_baseline" / "out" / "features.json").read_text())["features"]
        keep, names = t.default_features(feats)
        self.assertEqual(len(names), 92)
        self.assertFalse(set(names) & set(t.m04.DEFAULT_DROP))


class ScalerTests(unittest.TestCase):
    def test_minmax_fits_training_rows_only(self):
        train, test = np.array([[0.0, 3.0], [10.0, 3.0]]), np.array([[20.0, 3.0]])
        sc = t.Scaler("minmax").fit(train)
        np.testing.assert_allclose(sc.transform(train), [[0, 0], [1, 0]])
        np.testing.assert_allclose(sc.transform(test), [[2, 0]])   # not clipped; zero-range column -> 0

    def test_signed_log_handles_negatives_and_is_monotone(self):
        x = np.array([-1e12, -5.0, 0.0, 5.0, 1e12])
        z = t.signed_log(x)
        self.assertEqual(z[2], 0.0)
        self.assertTrue((np.diff(z) > 0).all())
        np.testing.assert_allclose(z[0], -z[-1])


class ImportIsolationTests(unittest.TestCase):
    def test_tree_model_code_never_imports_torch(self):
        """lightgbm and torch must not share a process (OpenMP clash on macOS); tree runs stay torch-free."""
        import subprocess
        import sys
        code = ("import importlib.util, sys; p = sys.argv[1]; "
                "s = importlib.util.spec_from_file_location('t', p); m = importlib.util.module_from_spec(s); "
                "s.loader.exec_module(m); m.m04.PARAMS; assert 'lightgbm' in sys.modules; "
                "assert 'torch' not in sys.modules, 'torch imported'")
        script = ROOT / "android_baseline" / "scripts" / "12_transformer.py"
        result = subprocess.run([sys.executable, "-I", "-c", code, str(script)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class EndToEndTests(unittest.TestCase):
    """A tiny run of every model through `cmd_run` and `cmd_summarize`, on synthetic data."""

    def test_runs_write_outputs_and_metrics_match_predictions(self):
        s, X = synthetic_sample()
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            old_runs, old_load = t.RUNS, t.load_data
            t.RUNS = runs
            t.load_data = lambda: (s, [f"f{i}" for i in range(X.shape[1])], X, list(range(X.shape[1])))
            try:
                (runs / "folds").mkdir()
                for split in ("group", "row"):
                    np.savez_compressed(runs / "folds" / f"{split}.npz", roles=t.make_roles(s, split))
                (runs / "K50").mkdir()
                np.save(runs / "K50" / "subset.npy", t.cap_subset(s, 50))
                # One process runs all three models here, so the tree models use 1 thread: lightgbm and torch
                # OpenMP thread pools deadlock in one process on macOS. Real runs use one model per process.
                for model, scaling, extra in (("transformer", "log", ["--epochs", "1", "--threads", "2"]),
                                              ("lightgbm", "raw", ["--threads", "1"]),
                                              ("rf", "raw", ["--train-apps", "20", "--threads", "1"])):
                    t.main(["run", "--model", model, "--split", "group", "--scaling", scaling, "--fold", "0",
                            "--cap", "50", *extra])
                folder = runs / "K50" / "transformer_group_log" / "fold0"
                for name in ("config.json", "history.csv", "best.pt", "scaler.npz", "predictions.parquet",
                             "metrics.json", "train.log"):
                    self.assertTrue((folder / name).is_file(), name)
                p = pd.read_parquet(folder / "predictions.parquet")
                roles = np.load(runs / "folds" / "group.npz")["roles"][0]
                self.assertEqual(sorted(p.row_id), sorted(s.row_id[roles == 2]), "test rows = full test fold")
                m = json.loads((folder / "metrics.json").read_text())
                y = (p.label == "malware").astype(int)
                self.assertAlmostEqual(m["accuracy"], float((p.pred == y).mean()))
                rf = json.loads((runs / "K50" / "rf_group_raw_n20" / "fold0" / "config.json").read_text())
                self.assertEqual(rf["n_fit_apps"], 20)
                with self.assertRaises(SystemExit):   # never overwrite an incomplete run
                    (runs / "K50" / "lightgbm_row_raw" / "fold1").mkdir(parents=True)
                    t.main(["run", "--model", "lightgbm", "--split", "row", "--scaling", "raw", "--fold", "1",
                            "--cap", "50", "--threads", "1"])
                t.main(["summarize", "--cap", "50"])
                summary = json.loads((runs / "K50" / "summary.json").read_text())
                self.assertEqual(set(summary), {"transformer_group_log", "lightgbm_group_raw", "rf_group_raw_n20"})
            finally:
                t.RUNS, t.load_data = old_runs, old_load


if __name__ == "__main__":
    unittest.main()
