"""All three generators and the contour control. No labels, queries or source images."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from contrastive.bundle import ADDED, EXTRA, LAYOUT, NEW


def pack(path):
    files = (
        FILES + ADDED + LAYOUT + NEW + [p for p in EXTRA if not p.startswith("run/")]
    )
    for folder in ("claims", "integrity", "patchvote"):
        files += [
            folder + "/" + key + ".py"
            for key in ("data", "generate", "shape", "paint", "studio")
        ]
    files += [
        "claims/fixed.py",
        "integrity/shift.py",
        "paths/data.py",
        "paths/local.py",
        "consensus/data.py",
        "pigments/data.py",
        "pigments/generate.py",
        "run/pigments/swatches.json",
    ]
    for folder in ("claims", "integrity", "integrity/shift", "patchvote"):
        for phase in ("base", "lessons"):
            prefix = "run/" + folder + "/" + phase
            files.extend(
                prefix + suffix for suffix in (".npz", "-sources.json", "-mesh.npz")
            )
    write(path, files=files, guide="patchvote/STUDIO.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    pack(p.parse_args().path)
