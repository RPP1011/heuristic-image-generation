"""Build a decoder-only gallery. No photographs, image encoder or fitted target."""

import base64
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

import bird
import camera
import constant_object
import parts
from codec import GAIN
from predict import RUN, library
from vocabulary import decode

ROOT = RUN.parent


def streams():
    out = {
        "Camera": camera.program(),
        "Toucan": bird.program(),
        "Sailboat": constant_object.program(),
    }
    out.update({name: parts.program(name) for name in parts.NAMES})
    out["IDs only"] = constant_object.ids_only()
    for i in range(1, 8):
        out[f"Camera {i}"] = camera.program(bool(i & 1), bool(i & 2), bool(i & 4))
    return out


def leaves(bits):
    """Inspect fields in preorder, returning the start of each leaf's RGB payload."""
    cursor = 0

    def read(n):
        nonlocal cursor
        pos = cursor
        cursor += n
        return int(bits[pos:cursor], 2)

    def visit(x, y, j):
        s = 4 << j
        if j and not read(1):
            for i in range(4):
                yield from visit(x + i % 2 * (s // 2), y + i // 2 * (s // 2), j - 1)
            return
        count = read(1)
        if count and j == 0:
            count += read(1)
        start = cursor
        rgb = tuple(read(5) for _ in range(3))
        pairs = tuple((read(8), read(4)) for _ in range(count))
        yield x, y, s, start, rgb, pairs

    for y, x in product(range(0, 128, 32), repeat=2):
        yield from visit(x, y, 3)
    if cursor != len(bits):
        raise ValueError("trailing data")


def audit(bits):
    rows = list(leaves(bits))
    keys = {(s, k) for _, _, s, _, _, pairs in rows for k, g in pairs if g}
    return {
        "bits": len(bits),
        "tiles": len(rows),
        "colors": len({r[4] for r in rows}),
        "patterns": len(keys),
        "sizes": sorted({r[2] for r in rows}),
        "gain_pairs": len({tuple(g for k, g in r[5]) for r in rows}),
    }


def render(bits):
    return np.rint(decode(bits, library("joint", 410))).astype("uint8")


def build():
    data = streams()
    packed = {
        "programs": data,
        "gains": GAIN.tolist(),
        "books": [
            base64.b64encode(b.astype("<f4").tobytes()).decode()
            for b in library("joint")
        ],
    }
    out = (
        (ROOT / "objects_view.html")
        .read_text()
        .replace("/*DATA*/null", json.dumps(packed, separators=(",", ":")))
    )
    (ROOT / "objects.html").write_text(out)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", help="JSON exported by the gallery")
    p.add_argument("--object", choices=list(streams()))
    p.add_argument("--out", default="decoded.png")
    args = p.parse_args()
    if args.program or args.object:
        bits = (
            json.loads(Path(args.program).read_text())["bits"]
            if args.program
            else streams()[args.object]
        )
        Image.fromarray(render(bits)).save(args.out)
        print(audit(bits))
    else:
        build()


if __name__ == "__main__":
    main()
