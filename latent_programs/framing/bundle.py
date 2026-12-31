"""Bundle both editors, including generation from typed prompts and a seed."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write

ADDED = [
    "framing/generate.py",
    "framing/scale.py",
    "framing/opposite.py",
    "framing/studio.py",
    "run/framing/radii.json",
    "backdrops/STUDIO.md",
]


def pack(path):
    write(path, files=FILES + ADDED, guide="framing/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
