"""Sample an existing scene at a new resolution, optionally using a finer token grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode, render
from confluence.code import book

from .program import edited, signal


def wide_roundtrip(field):
    """Use the same 4x4 expansion and codebook over a single larger grid."""
    h, w, _ = field.shape
    if h % 4 or w % 4:
        raise ValueError("The codec needs a multiple of four pixels on each axis")
    z = encode(field[None], book())
    return render(z, book())[0].round().astype(np.uint8)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--patch", type=Path)
    parser.add_argument(
        "--codec",
        action="store_true",
        help="Use a single grid with size/4 tokens per axis",
    )
    args = parser.parse_args()
    p = json.loads(args.scene.read_text())
    if args.patch:
        p = edited(p, json.loads(args.patch.read_text()))
    field = signal(p, size=args.size)
    image = wide_roundtrip(field) if args.codec else field.round().astype(np.uint8)
    Image.fromarray(image).save(args.output)


if __name__ == "__main__":
    run()
