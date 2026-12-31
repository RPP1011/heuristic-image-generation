"""Edit an actual pose's vertices without consulting the training photos."""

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
from distinctive import generate as previous
from distinctive.surface.data import ROOT as BEFORE
from elastic.mesh import bend, lattice

from . import fixed, generate
from .data import FIXED, ROOT

MODELS = (previous, fixed, generate)
MESHES = (BEFORE, FIXED, ROOT)


@lru_cache(maxsize=3)
def fields(root):
    book = defaultdict(list)
    for name in ("base", "lessons"):
        with np.load(root / (name + "-mesh.npz")) as f:
            for w, nodes in zip(f["words"], f["nodes"], strict=True):
                book[str(w)].append(nodes)
    return dict(book)


def controls(prompt, seed, fit, *, models=MODELS, meshes=MESHES):
    bank = models[fit].vocabulary()
    names, _ = parse(prompt, bank)
    for j, w in enumerate(names):
        k, _ = draw(w, seed, names[:j].count(w), bank[w])
        alpha = bank[w][k][0][..., 7]
        solid = np.argwhere(alpha >= 16)
        center = 2 * (solid.min(0) + solid.max(0) + 1)[::-1]
        yield w, k, np.argwhere(alpha > 0), fields(meshes[fit])[w][k], center


def plan(prompt, seed=23, *, subject=1, fit=2, mix, models=MODELS, meshes=MESHES):
    if fit not in range(3):
        raise ValueError("Choose fit 0, 1 or 2")
    z = models[fit].plan(prompt, seed)
    if not 1 <= subject < len(z["groups"]):
        raise ValueError("Select a subject starting at 1")
    _, _, sites, nodes, _ = list(
        controls(prompt, seed, fit, models=models, meshes=meshes)
    )[subject - 1]
    bend(z["groups"][subject], sites, lattice(nodes, mix))
    return z


def main(planner=plan):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--fit", type=int, choices=range(3), default=2)
    parser.add_argument("--mix", type=float, nargs=3, required=True)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("bent"))
    a = parser.parse_args()
    try:
        z = planner(a.prompt, a.seed, subject=a.subject, fit=a.fit, mix=a.mix)
    except ValueError as e:
        parser.error(str(e))
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(a.out / "image.png")


if __name__ == "__main__":
    main()
