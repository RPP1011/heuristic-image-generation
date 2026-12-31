"""Time existing Model.ground on a fixed stride through the mask questions."""

import hashlib
import json
import time

import numpy as np

from program import Model, tokens

from .fetch import ROOT
from .study import OUT


def main():
    model = Model()
    report = json.loads((OUT / "grounding.json").read_text())
    missing = set(report["existing_unknown"])
    cases = [
        (row["image"], row["name"])
        for row in report["cases"][::8]
        if row["name"] not in missing and tokens(row["name"])
    ]
    needed = {i for i, _ in cases}
    grids = {}
    for name in json.loads((OUT / "manifest.json").read_text())["files"]:
        if name.startswith("shard"):
            with np.load(ROOT / ("coco" + name[5:] + ".npz")) as data:
                grids.update(
                    (int(i), g)
                    for i, g in zip(data["ids"], data["grids"])
                    if i in needed
                )
    start = time.perf_counter()
    maps = [model.ground(grids[i], name) for i, name in cases]
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "calls": len(maps),
                "seconds": elapsed,
                "sha256": hashlib.sha256(np.stack(maps).tobytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
