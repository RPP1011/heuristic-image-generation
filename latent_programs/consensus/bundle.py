"""Assemble just the runtime, shape controls and numerical evidence for generation."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from contrastive.bundle import ADDED, EXTRA, LAYOUT, NEW


def pack(path):
    runtime = [
        "consensus/" + k + ".py"
        for k in ["data", "generate", "fixed", "studio", "shape", "paint"]
    ]
    color = ["pigments/data.py", "pigments/generate.py", "run/pigments/swatches.json"]
    weights = [
        "run/consensus/" + folder + k + ext
        for folder in ["", "fixed/"]
        for k in ["base", "lessons"]
        for ext in [".npz", "-sources.json", "-mesh.npz"]
    ]
    write(
        path,
        files=FILES
        + ADDED
        + LAYOUT
        + NEW
        + EXTRA
        + runtime
        + color
        + weights
        + [
            "run/consensus/sources.npz",
            "run/distinctive/base-sources.json",
            "run/distinctive/lessons-sources.json",
        ],
        guide="consensus/STUDIO.md",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    pack(p.parse_args().out)
