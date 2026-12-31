"""Encode eight RGB observations or program a stand-alone one-byte motion scene."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import crossing, crossing_plane, drift
from .anchor_replay import heat
from .crossing_program import Program
from .drift_eval import build

MAGIC = b"HLM1"


def layout(n):
    """Version one reuses the exact seeded RGB lattice. No observed colors."""
    return crossing_plane.encode(np.zeros((8, 128, 128, 3), np.uint8), n)


def pack(cloud, code):
    """RGB5 in two bytes, then the x/y velocity byte. Check the lattice first."""
    grid, _, _, _ = layout(len(cloud))
    if (
        cloud.dtype != np.uint8
        or cloud.shape != grid.shape
        or code.shape != (len(grid),)
    ):
        raise ValueError("invalid cloud or motion count")
    if not np.array_equal(grid[:, [0, 1, 2, 5]], cloud[:, [0, 1, 2, 5]]) or np.any(
        cloud[:, 3] > 127
    ):
        raise ValueError("only the fixed RGB lattice can be elided")
    crossing.unpack(code)
    payload = np.column_stack([cloud[:, 3:5], code]).tobytes()
    return MAGIC + hashlib.sha256(grid.tobytes() + payload).digest() + payload


def read(data):
    if data[:4] != MAGIC or len(data) < 60 or (len(data) - 36) % 3:
        raise ValueError("invalid scene header or length")
    records = np.frombuffer(data[36:], np.uint8).reshape(-1, 3)
    grid, o, r, src = layout(len(records))
    if hashlib.sha256(grid.tobytes() + data[36:]).digest() != data[4:36]:
        raise ValueError("lattice or payload differs from the original")
    grid[:, 3:5] = records[:, :2]
    return Program(grid, records[:, 2], o, r, src)


def encode(images, budget=16384):
    model = build(images, budget)
    return pack(model.cloud, model.code)


def inspect(model, index, query, rate, tint):
    group = drift.discover(model, index)
    ids = group.pop("sets")["group"]
    base, edit = model.draw(model.src[0], query, ids, rate=rate, tint=tint)
    trace = {
        "source": int(crossing.TIMES[index]),
        "query": query,
        "rate": rate,
        "rgb5": list(tint),
        "group": group,
        "ids": ids.tolist(),
        "first_point": {
            "id": int(ids[0]),
            "motion_byte": int(model.code[ids[0]]),
            "velocity": (model.speed[ids[0]] / 8).tolist(),
        },
    }
    return base, edit, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--encode", nargs=8, type=Path, metavar="PNG")
    parser.add_argument(
        "--source", type=int, choices=crossing.TIMES.tolist(), default=3
    )
    parser.add_argument("--query", type=int, choices=range(24), default=5)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--tint", type=int, nargs=3, default=(20, -18, 6))
    parser.add_argument(
        "--out", type=Path, default=Path("cache/motion/crossing/replay")
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.encode:
        images = np.stack(
            [np.asarray(Image.open(p).convert("RGB")) for p in args.encode]
        )
        payload = encode(images)
        with args.scene.open("xb") as f:
            f.write(payload)
    model = read(args.scene.read_bytes())
    index = crossing.TIMES.tolist().index(args.source)
    base, edit, trace = inspect(model, index, args.query, args.rate, args.tint)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, img in (("base", base), ("edit", edit), ("change", heat(base, edit))):
        Image.fromarray(img).save(args.out / (name + ".png"))
    (args.out / "trace.json").write_text(
        json.dumps(trace, indent=1, allow_nan=False) + "\n"
    )
    print(args.scene, len(model.code), trace["group"]["seed"], args.out)
