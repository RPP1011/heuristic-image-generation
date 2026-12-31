"""Export the inference-only planner, prior controls and offline editors."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from framing.bundle import ADDED
from layout.bundle import LAYOUT

NEW = (
    ["recurrence/" + p + ".py" for p in ("data", "generate", "fixed", "studio")]
    + [
        "run/recurrence/" + folder + phase + ".npz"
        for folder in ["fixed/", ""]
        for phase in ("base", "lessons")
    ]
    + ["layout/STUDIO.md"]
)


def pack(path):
    write(path, files=FILES + ADDED + LAYOUT + NEW, guide="recurrence/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
