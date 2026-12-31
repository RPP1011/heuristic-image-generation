"""Generate a prompt with a seeded bend or set a single subject's shape by hand."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from contours.generate import draw
from discovery.generate import parse
from discovery.geometry import decode
from recurrence.generate import vocab

from . import fixed
from .data import ROOT
from .mesh import DRAWS, bend, lattice


@lru_cache(maxsize=2)
def fields(lessons=True):
    book = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with np.load(ROOT / (phase + ".npz")) as f:
            for w, n in zip(f["words"], f["nodes"], strict=True):
                book[str(w)].append(n)
    return dict(book)


def index(word, seed, occurrence=0):
    digest = hashlib.sha256(f"bend/{seed}/{word}/{occurrence}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % len(DRAWS)


def controls(prompt, seed, lessons=True):
    modes = vocab(fixed.ROOT, lessons)
    words, _ = parse(prompt, modes)
    for i, w in enumerate(words):
        k = words[:i].count(w)
        j, _ = draw(w, seed, k, modes[w])
        sites = np.argwhere(modes[w][j][0][..., 7] > 0)
        yield sites, fields(lessons)[w][j], DRAWS[index(w, seed, k)]


def plan(prompt, seed=23, lessons=True, *, corrected=False, mix=None, subject=1):
    z = fixed.plan(prompt, seed, lessons, corrected=corrected)
    if not 1 <= subject < len(z["groups"]):
        raise ValueError("Select an existing subject, starting from 1")
    for j, (sites, nodes, default) in enumerate(controls(prompt, seed, lessons), 1):
        weights = mix if j == subject and mix is not None else default
        bend(z["groups"][j], sites, lattice(nodes, weights))
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--mix", type=float, nargs=3, metavar=("A", "B", "C"))
    parser.add_argument("--subject", type=int, default=1)
    args = parser.parse_args()
    try:
        z = plan(
            args.prompt,
            args.seed,
            mix=args.mix,
            subject=args.subject,
            corrected=args.corrected,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "state.json").write_text(
            json.dumps(z, separators=(",", ":")) + "\n"
        )
        Image.fromarray(decode(z)).save(args.out / "image.png")
        for i, (_, _, mix) in enumerate(controls(args.prompt, args.seed), 1):
            print(
                i,
                args.mix
                if i == args.subject and args.mix is not None
                else mix.tolist(),
            )
    except ValueError as e:
        parser.error(str(e))
