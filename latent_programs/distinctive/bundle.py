"""Pack prompt generation and geometry edits without any training or evaluation frames."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from extent.bundle import EXTRA
from framing.bundle import ADDED
from layout.bundle import LAYOUT
from recurrence.bundle import NEW

UPDATED = [
    "distinctive/" + name + ".py" for name in ("data", "generate", "fixed", "studio")
] + [
    "run/distinctive/" + prefix + phase + ".npz"
    for prefix in ("", "fixed/")
    for phase in ("base", "lessons")
]


UPDATED += (
    [p for p in EXTRA if p.endswith(".py")]
    + [
        "distinctive/surface/" + name + ".py"
        for name in ("data", "generate", "fixed", "studio")
    ]
    + [
        "run/distinctive/surface/" + prefix + phase + ".npz"
        for prefix in ("", "support/")
        for phase in ("base", "lessons")
    ]
)


def pack(path):
    write(
        path,
        files=FILES + ADDED + LAYOUT + NEW + UPDATED,
        guide="distinctive/STUDIO.md",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
