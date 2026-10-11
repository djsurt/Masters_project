"""Build a PyTorch-only RunPod archive, including the saved reference splits."""
from bundle_utils import ROOT, build_bundle


def main():
    files = ["malware_detection/__init__.py", "tests/__init__.py",
             "tests/pytorch/__init__.py", "tests/pytorch/test_pipeline.py",
             "requirements/pytorch.txt", "docs/TORCH_RUNPOD_GUIDE.md",
             "scripts/build_torch_bundle.py", "scripts/bundle_utils.py",
             "data/Malware dataset.csv"]
    files.extend(str(p.relative_to(ROOT)) for p in sorted(
        (ROOT / "malware_detection/pytorch").glob("*.py")))
    reference_root = ROOT / "reference_splits"
    if not reference_root.is_dir():
        reference_root = ROOT / "runpod-results/runs"
    references = []
    for split in ("row", "hash"):
        for seed in range(42, 47):
            for filename in ("split.csv", "config.json", "metrics.json"):
                relative = f"paper_{split}_five/seed_{seed}/{filename}"
                references.append((reference_root / relative, f"reference_splits/{relative}"))
    build_bundle("torch", files, references)


if __name__ == "__main__":
    main()
