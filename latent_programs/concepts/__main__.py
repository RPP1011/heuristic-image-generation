"""Teach new identifiers from local images, inspect predictions and write edits."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from codec import encode
from knowledge.render import replay

from .data import CACHE
from .decode import export
from .edit import write
from .model import Learner


def grid(path):
    with Image.open(path) as image:
        rgb = (
            ImageOps.exif_transpose(image)
            .convert("RGB")
            .resize((128, 128), Image.Resampling.BOX)
        )
    return encode(np.asarray(rgb)[None], np.load("run/book.npy"))[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["teach", "locate", "edit", "decode"])
    p.add_argument("term")
    p.add_argument("photo", type=Path, nargs="?")
    p.add_argument(
        "--at",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="zero-based grid coordinates, 0 to 31",
    )
    p.add_argument("--other", type=int, nargs=2, metavar=("X", "Y"))
    p.add_argument("--lesson", type=Path, default=CACHE / "lesson.json")
    p.add_argument("--out", type=Path, default=CACHE / "example")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--strength", type=float, default=2.5)
    p.add_argument(
        "--stage", choices=("unseen", "initial", "revised"), default="revised"
    )
    p.add_argument("--rgb", type=int, nargs=3, default=[4, -2, 1])
    a = p.parse_args()
    m = Learner()
    if a.lesson.exists():
        m.extra = json.loads(a.lesson.read_text())
    if a.action == "decode":
        if not 0 < a.strength <= 8 or a.seed < 0:
            p.error("use a positive strength at most 8 and a nonnegative seed")
        export(m, a.term, a.out, a.seed, a.strength, a.stage)
        print("wrote", a.out)
        return
    if a.action == "edit":
        program = write(m, a.term, a.seed, tuple(a.rgb))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "program.json").write_text(json.dumps(asdict(program)) + "\n")
        Image.fromarray(replay(program)[1]).save(a.out / "edit.png")
        print("wrote", a.out)
        return
    if not a.photo:
        p.error("supply a photo")
    z = grid(a.photo)
    if a.action == "teach":
        if a.at is None or a.other is None:
            p.error("--at and --other are required for teaching")
        n = m.teach(a.term, z, a.at, a.other)
        a.lesson.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.lesson.with_name(a.lesson.name + ".tmp")
        tmp.write_text(json.dumps(m.extra, separators=(",", ":")) + "\n")
        tmp.replace(a.lesson)
        print(a.term, n, "distinct teaching images")
        return
    if (a.at is None) != (a.other is None):
        p.error("supply both --at and --other or neither")
    heat = m.locate(a.term, z, a.stage)
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    report = {
        "term": a.term,
        "support": m.evidence(a.term, a.stage)[0],
        "peak_xy": [int(x), int(y)] if np.ptp(heat) else None,
    }
    if a.at is not None:
        report.update(m.explain(a.term, z, a.at, a.other, a.stage))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "prediction.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(a.out / "response.npy", heat)
    gray = np.rint((heat - heat.min()) * 255 / max(float(np.ptp(heat)), 1e-7)).astype(
        np.uint8
    )
    Image.fromarray(gray).resize((512, 512), Image.Resampling.NEAREST).save(
        a.out / "response.png"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
