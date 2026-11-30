"""Shared packaging paths; this module imports neither ML framework."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def build_bundle(name, files, extra_members=(), compresslevel=9):
    members = [(ROOT / relative, relative) for relative in files]
    members.extend(extra_members)
    for source, _ in members:
        if not source.is_file():
            raise FileNotFoundError(source)
    output = ROOT / "artifacts" / "bundles" / f"runpod-{name}-reproduction.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", compresslevel=compresslevel) as archive:
        for source, destination in members:
            archive.add(source, arcname=f"{name}-reproduction/{destination}")
    print(f"Built {output} ({output.stat().st_size / 1024**2:.1f} MiB)")
