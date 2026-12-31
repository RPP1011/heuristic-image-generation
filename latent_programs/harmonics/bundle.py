"""Export the four inference variants and shared geometry editor."""

import argparse
from pathlib import Path

from backdrops.bundle import write
from confluence.bundle import FILES

ADDITIONS = [
    "harmonics/" + p + ".py" for p in ("choice", "data", "field", "generate", "studio")
] + [
    "harmonics/spatial.js",
    "run/backdrops/weights.json",
    "run/harmonics/base.npz",
    "run/harmonics/lessons.npz",
]


def pack(target):
    write(target, files=FILES + ADDITIONS, guide="harmonics/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
