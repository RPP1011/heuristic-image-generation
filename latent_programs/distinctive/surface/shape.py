"""Manually move the mesh using the selected pose's own registration fields."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from contours.generate import draw
from discovery.generate import parse
from discovery.geometry import decode
from elastic.editor import attach
from elastic.mesh import bend, lattice

from . import generate
from .data import CACHE, ROOT
from .studio import MODELS


@lru_cache(maxsize=1)
def fields():
    rows = defaultdict(list)
    for phase in ["base", "lessons"]:
        with np.load(ROOT / (phase + "-mesh.npz")) as f:
            for word, nodes in zip(f["words"], f["nodes"], strict=True):
                rows[str(word)].append(nodes)
    return dict(rows)


def controls(prompt, seed):
    modes = generate.vocabulary()
    terms, _ = parse(prompt, modes)
    for i, w in enumerate(terms):
        j, _ = draw(w, seed, terms[:i].count(w), modes[w])
        alpha = modes[w][j][0][..., 7]
        core = np.argwhere(alpha >= 16)
        center = 2 * (core.min(0) + core.max(0) + 1)[::-1]
        yield np.argwhere(alpha > 0), fields()[w][j], center


def plan(prompt, seed=23, *, mix, subject=1, material=2):
    if material not in range(3):
        raise ValueError("Choose material 0, 1 or 2")
    z = MODELS[material].plan(prompt, seed)
    if not 1 <= subject < len(z["groups"]):
        raise ValueError("Select a subject, starting from 1")
    sites, nodes, _ = list(controls(prompt, seed))[subject - 1]
    bend(z["groups"][subject], sites, lattice(nodes, mix))
    return z


def add_mesh(path, rows):
    data = []
    for _, _, prompt, seed, _ in rows:
        data.append(
            [
                [*center.tolist(), nodes.tolist(), [1 / 3] * 3]
                for _, nodes, center in controls(prompt, seed)
            ]
        )
    return attach(path, manual=data)


def upgrade():
    # Reuse the archived frozen scenes verbatim, only adding the manual controls.
    source = (CACHE / "scenes.html").read_text()
    prefix = '"language":'
    start = source.index(prefix) + len(prefix)
    rows, _ = json.JSONDecoder().raw_decode(source, start)
    assert len(rows) == 520
    path = CACHE / "shapes.html"
    path.write_text(source)
    return add_mesh(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--material", type=int, default=2, choices=range(3))
    parser.add_argument("--mix", type=float, nargs=3)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("bent"))
    parser.add_argument("--frozen-editor", action="store_true")
    args = parser.parse_args()
    if args.frozen_editor:
        print(upgrade())
    else:
        if not args.prompt or args.mix is None:
            parser.error("Supply a prompt and --mix A B C")
        try:
            z = plan(
                args.prompt,
                args.seed,
                mix=args.mix,
                subject=args.subject,
                material=args.material,
            )
        except ValueError as e:
            parser.error(str(e))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "state.json").write_text(
            json.dumps(z, separators=(",", ":")) + "\n"
        )
        Image.fromarray(decode(z)).save(args.out / "image.png")
