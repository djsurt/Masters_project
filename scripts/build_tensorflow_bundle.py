"""Build a TensorFlow-only RunPod archive with the organized package layout."""
from bundle_utils import ROOT, build_bundle


def main():
    files = ["malware_detection/__init__.py", "tests/__init__.py",
             "requirements/tensorflow-runpod.txt", "docs/RUNPOD_GUIDE.md",
             "scripts/build_tensorflow_bundle.py", "scripts/bundle_utils.py",
             "data/Malware dataset.csv"]
    for directory in ("malware_detection/tensorflow", "tests/tensorflow"):
        files.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT / directory).glob("*.py")))
    build_bundle("paper", files)


if __name__ == "__main__":
    main()
