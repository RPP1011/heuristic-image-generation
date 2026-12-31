"""Portable offline generator, both variants and the previous comparison."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from framing.bundle import ADDED
from layout.bundle import LAYOUT
from recurrence.bundle import NEW

EXTRA = (
    ["extent/" + name + ".py" for name in ("data", "generate", "shape", "studio")]
    + [
        "run/extent/" + k + phase + ".npz"
        for k in ("", "shape/")
        for phase in ("base", "lessons")
    ]
    + ["recurrence/STUDIO.md"]
)


def pack(path):
    write(path, files=FILES + ADDED + LAYOUT + NEW + EXTRA, guide="extent/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
