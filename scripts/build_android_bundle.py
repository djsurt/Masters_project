"""Build the RunPod archive for the Android Transformer / LightGBM / RF comparison (12_transformer.py).

Ships the code, tests, the cached 101-feature matrix, the sample row IDs, and the verified fold and per-app cap
files, so the pod runs exactly the folds checked locally. Build `folds` and `subset --cap 200` first.
"""
from bundle_utils import ROOT, build_bundle

CAP = 200


def main():
    files = [
        "malware_detection/__init__.py", "malware_detection/pytorch/__init__.py",
        "malware_detection/pytorch/model.py",
        "tests/__init__.py", "tests/android/__init__.py", "tests/android/test_transformer_pipeline.py",
        "requirements/android_baseline.txt", "requirements/pytorch.txt",
        "scripts/build_android_bundle.py", "scripts/bundle_utils.py",
        "android_baseline/RUNPOD.md",
        "android_baseline/scripts/03_sample.py", "android_baseline/scripts/04_train.py",
        "android_baseline/scripts/12_transformer.py",
        "android_baseline/config/clock_features.json",
        "android_baseline/out/features.json", "android_baseline/out/sample_row_ids.parquet",
        "android_baseline/out/cache/X.npy",
        "android_baseline/out/transformer/folds/group.npz", "android_baseline/out/transformer/folds/row.npz",
        f"android_baseline/out/transformer/K{CAP}/subset.npy", f"android_baseline/out/transformer/K{CAP}/subset.json",
    ]
    # X.npy is 3.2 GB of float32 that compresses to about 12%; level 6 is close to level 9 and much faster.
    build_bundle("android", files, compresslevel=6)


if __name__ == "__main__":
    main()
