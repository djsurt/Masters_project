"""Package all five AnchorPaper baselines with their paired reference splits."""

from bundle_utils import ROOT, build_bundle


def main():
    files = [
        "malware_detection/__init__.py",
        "malware_detection/pytorch/__init__.py",
        "malware_detection/pytorch/data.py",
        "malware_detection/pytorch/model.py",
        "malware_detection/pytorch/train.py",
        "tests/__init__.py",
        "requirements/pytorch.txt",
        "requirements/baselines.txt",
        "docs/BASELINE_GUIDE.md",
        "docs/REPRODUCTION_RESULTS.md",
        "scripts/build_baseline_bundle.py",
        "scripts/bundle_utils.py",
        "data/Malware dataset.csv",
    ]
    for directory in ("malware_detection/baselines", "tests/baselines"):
        files.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / directory).glob("*.py")))
    reference_root = ROOT / "reference_splits"
    if not reference_root.is_dir():
        reference_root = ROOT / "runpod-results/runs"
    references = []
    for split in ("row", "hash"):
        for seed in range(42, 47):
            for filename in ("split.csv", "config.json", "metrics.json"):
                relative = f"paper_{split}_five/seed_{seed}/{filename}"
                references.append((reference_root / relative, f"reference_splits/{relative}"))
    build_bundle("baselines", files, references)


if __name__ == "__main__":
    main()
