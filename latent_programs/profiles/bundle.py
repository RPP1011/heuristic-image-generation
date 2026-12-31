"""Pack prompt generation and geometry edits without any training or evaluation frames."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from extent.bundle import EXTRA
from framing.bundle import ADDED
from layout.bundle import LAYOUT
from recurrence.bundle import NEW

UPDATED = (
    [p for p in EXTRA if p.endswith(".py")]
    + ["profiles/" + name + ".py" for name in ("data", "generate", "shape", "studio")]
    + [
        "run/profiles/" + prefix + phase + ".npz"
        for prefix in ("", "shape/")
        for phase in ("base", "lessons")
    ]
)


def pack(path):
    write(
        path, files=FILES + ADDED + LAYOUT + NEW + UPDATED, guide="profiles/STUDIO.md"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
