"""Pack a self-contained decoder, latent writer and offline comparison."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZipFile

from backdrops.bundle import write
from claims.bundle import pack as generator

from .scene import ROOT


def pack(path):
    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "generator.zip"
        generator(baseline)
        with ZipFile(baseline) as f:
            files = [
                k
                for k in f.namelist()
                if k not in {"README.md", "SHA256SUMS"}
                and not k.endswith("__init__.py")
            ]
    files += ["bisect_pose/scene.py", "bisect_pose/write.py", "claims/STUDIO.md"]
    files.extend(
        str(p)
        for p in ROOT.rglob("*")
        if p.suffix in {".html", ".png", ".json"}
        and p.name not in {"hashes.json", "ledger.json"}
    )
    write(path, files=files, guide="bisect_pose/PLAY.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
