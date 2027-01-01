"""Include the earlier six author-supplied scenes without running their parser."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from tabby.program import signal

from .studio import save, store

EARLIER = [
    (1282, 866, 866),
    (1280, 1024, 1024),
    (1172, 545, 545),
    (1288, 1748, 438),
    (1278, 578, 578),
    (1119, 1024, 1024),
]


def pane(args):
    src, dst, row = args
    n = row["number"]
    src = src / str(n)
    dst = dst / "previous" / str(n)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["scene.json", "tokens.json", "field-1024.png", "decoded.png"]:
        shutil.copyfile(src / name, dst / name)
    ref, w, h = EARLIER[n - 1]
    if w == 1024:
        shutil.copyfile(dst / "field-1024.png", dst / "matched.png")
    elif w == h:
        store(
            dst / "matched.png",
            signal(json.loads((dst / "scene.json").read_bytes()), size=w),
        )
    else:
        for x, y, label in [(w, h, "matched"), (2048, 512, "paper-resolution")]:
            raw = subprocess.check_output(
                [
                    "node",
                    str(Path(__file__).with_name("panorama.mjs")),
                    str(dst / "scene.json"),
                    str(x),
                    str(y),
                ]
            )
            Image.frombytes("RGBA", (x, y), raw).convert("RGB").save(
                dst / (label + ".png")
            )
    save(
        dst / "record.json",
        row | {"xref": ref, "dimensions": [w, h], "pool_index": row["index"]},
    )
    print(n, w, h, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                pane,
                [
                    (args.src, args.out, r)
                    for r in json.loads((args.src / "selected.json").read_bytes())
                ],
            )
        )
