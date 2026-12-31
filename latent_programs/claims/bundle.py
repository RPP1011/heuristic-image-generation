"""Include inference weights and geometry controls, excluding scoring and input data."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from contrastive.bundle import ADDED, EXTRA, LAYOUT, NEW


def pack(path):
    files = (
        FILES
        + ADDED
        + LAYOUT
        + NEW
        + [name for name in EXTRA if not name.startswith("run/")]
    )
    files += [
        "claims/" + key + ".py"
        for key in ("data", "shape", "studio", "generate", "fixed", "paint")
    ]
    files += [
        "pigments/data.py",
        "pigments/generate.py",
        "run/pigments/swatches.json",
        "consensus/data.py",
        "paths/data.py",
        "paths/local.py",
    ]
    for folder in ["paths/local", "claims/fixed", "claims"]:
        for phase in ["base", "lessons"]:
            prefix = "run/" + folder + "/" + phase
            files.extend([prefix + ".npz", prefix + "-sources.json"])
            mesh = "run/consensus/" + phase if folder == "paths/local" else prefix
            files.append(mesh + "-mesh.npz")
    write(path, files=files, guide="claims/STUDIO.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    pack(p.parse_args().out)
