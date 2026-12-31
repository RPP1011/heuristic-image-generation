"""Change colors selectively using evidence of which materials look alike under speech."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from discovery.geometry import decode
from distinctive.generate import plan as prior
from pigments.data import ROOT as PREVIOUS
from pigments.generate import apply, strip

ROOT = PREVIOUS / "select"
METHODS = ["constant", "broad", "narrow", "distribution", "displaced", "combined"]


def ramp(value, low, high):
    x = np.clip((value - low) / (high - low), 0, 1)
    return x * x * (3 - 2 * x)


def profile(rgb, vote):
    lab = cv2.cvtColor(rgb.reshape(1, -1, 3).astype("f"), cv2.COLOR_RGB2LAB)[0].astype(
        "d"
    )
    bins = np.floor((lab * [2.55, 1, 1] + [8, 136, 136]) / 16).clip(0, 16).astype(int)
    scores = vote[:, np.ravel_multi_index(bins.T, (17,) * 3)].T.astype("d") / 2048
    mass = np.exp(scores - scores.max(1, keepdims=True))
    return lab, np.sqrt(mass / mass.sum(1, keepdims=True))


def field(anchor, other, p, q):
    delta = other - anchor
    broad = np.exp(-0.47 * ((delta / [26, 17, 17]) ** 2).sum(-1))
    narrow = np.exp(-0.5 * ((delta / [18, 12, 12]) ** 2).sum(-1))
    speech = ramp((p * q).sum(-1), 0.52, 0.90)
    return np.stack(
        [
            np.ones_like(broad),
            ramp(broad, 0.09, 0.69),
            ramp(narrow, 0.18, 0.76),
            speech,
        ],
        axis=-1,
    )


@lru_cache(maxsize=1)
def tables():
    with np.load(ROOT / "excluded.npz") as f:
        return dict(zip(f["nouns"].tolist(), f["vote"], strict=True))


def selector(group, noun, lab, center, cell):
    if cell is not None:
        if not 1 <= cell <= len(lab):
            raise ValueError("Select a cell starting at one, within the chosen subject")
        center = lab[cell - 1]
    rgb = cv2.cvtColor(np.vstack([center, lab]).astype("f")[None], cv2.COLOR_LAB2RGB)[0]
    colors, p = profile(rgb, tables()[noun])
    pred = field(colors[0], colors[1:], p[0], p[1:])
    return center, pred[:, 2] * pred[:, 3]


def plan(prompt, seed=23, lessons=True, *, corrected=False, subject=1, cell=None):
    name, pairs = strip(prompt, lessons)
    z = prior(name, seed, lessons=lessons, corrected=corrected)
    if not 1 <= subject <= len(pairs) or (
        cell is not None and not pairs[subject - 1][1]
    ):
        raise ValueError("Choose a subject with a requested color")

    def choose(i, g, n, lab, center):
        return selector(g, n, lab, center, cell if i == subject else None)

    return apply(z, pairs, choose=choose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--cell", type=int)
    parser.add_argument("--out", type=Path, default=Path("selected"))
    args = parser.parse_args()
    try:
        z = plan(args.prompt, args.seed, subject=args.subject, cell=args.cell)
    except ValueError as e:
        parser.error(str(e))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
