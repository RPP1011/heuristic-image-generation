"""Package generation, direct coordinate editing and inert provenance counts."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from framing.bundle import ADDED
from layout.bundle import LAYOUT
from recurrence.bundle import NEW

EXTRA = (
    [
        "distinctive/data.py",
        "distinctive/generate.py",
        "distinctive/surface/data.py",
        "elastic/mesh.py",
        "elastic/bend.js",
        "elastic/editor.py",
        "contrastive/context.js",
        "run/contrastive/sources-pools.json",
    ]
    + [
        "contrastive/" + p + ".py"
        for p in ("data", "fixed", "generate", "studio", "shape")
    ]
    + [
        "run/" + f + "/" + p
        for f in ("distinctive", "contrastive/all", "contrastive")
        for p in ("base.npz", "lessons.npz")
    ]
    + [
        "run/" + f + "/" + p
        for f in ("distinctive/surface", "contrastive/all", "contrastive")
        for p in ("base-mesh.npz", "lessons-mesh.npz")
    ]
    + ["run/contrastive/" + p + "-sources.json" for p in ("base", "lessons")]
)


def pack(path):
    write(
        path, files=FILES + ADDED + LAYOUT + NEW + EXTRA, guide="contrastive/STUDIO.md"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
