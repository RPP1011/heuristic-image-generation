"""Text and seed to explicit geometric programs. No images or input points."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .corpus import OUT
from .geometry import body, component, decode, scene


@lru_cache(maxsize=2)
def vocabulary(lessons=True):
    words = {}
    for name in ["base", "lessons"] if lessons else ["base"]:
        with np.load(OUT / (name + ".npz")) as f:
            arrays = f["params"]
            for w, values in zip(f["words"], arrays, strict=True):
                if w in words:
                    raise ValueError("lesson overwrote existing word")
                words[str(w)] = values
    return words


def parse(prompt, known):
    terms = re.findall("[a-z]+", prompt.lower())
    if len(terms) > 1:
        terms = [w for w in terms if w not in ("an", "a", "the", "of", "to")]
    if len(terms) not in (1, 3) or any(w not in known for w in terms[::2]):
        raise ValueError("Use one supported term or two joined by a spatial relation")
    return terms[::2], terms[1] if len(terms) > 1 else None


def realize(modes, rng, pair):
    # A draw changes geometry, mode, color and gain together. All values
    # are materialized in the scene, including discarded support and tint.
    label = rng.choice(2, p=[0.6, 0.4])
    state = modes[label].astype(int)
    alpha = state[..., 7]
    fg = np.argwhere(alpha >= 14)
    if len(fg) < 8:
        fg = np.argwhere(alpha >= 0)
    lo, hi = fg.min(0), fg.max(0)
    cy, cx = (hi + lo + 1) * 2
    w, h = 4 * (hi - lo + 1)[::-1]
    scale = (113 if pair else 202) / max(w, h, 61)
    exposure = rng.uniform(0.95, 1.08)
    color = rng.integers(-1, 2, 3)
    group = body(0, 0, [])
    group["join"] = True
    group["angle"] = int(rng.integers(-4, 5))
    group["width"] = round(100 * scale * rng.uniform(0.95, 1.05))
    group["height"] = round(100 * scale * rng.uniform(0.95, 1.05))
    rgb = np.rint(exposure * state[..., 1:4] + color).clip(0, 31).astype(int)
    gain = np.rint(state[..., 4:7] * exposure).clip(-31, 31).astype(int)
    opacity = np.rint(np.clip((alpha - 4) * 1.28, 0, 31)).astype(int)
    fringe = rgb[alpha < 10]
    base = np.median(fringe, axis=0) if len(fringe) else np.array([22, 22, 22])
    for y, x in np.argwhere(opacity > 0):
        part = component(
            state[y, x, 0],
            4 * x + 2 - cx,
            4 * y + 2 - cy,
            4,
            4,
            0,
            rgb[y, x],
            gain[y, x],
            opacity[y, x],
        )
        group["parts"].append(part)
    if not group["parts"]:
        raise ValueError("No support in this word mode")
    return group, base, np.array([w * group["width"] / 100, h * group["height"] / 100])


def plan(prompt, seed=23, *, lessons=True):
    lexicon = vocabulary(lessons)
    words, relation = parse(prompt, lexicon)
    rng = np.random.default_rng(seed)
    groups, colors, extent = zip(
        *(realize(lexicon[w], rng, bool(relation)) for w in words), strict=True
    )
    middle = np.array([128, 128]) + rng.integers(-5, 6, 2)
    if relation:
        spatial = json.loads((OUT / "spatial.json").read_text())
        if relation not in spatial:
            raise ValueError("Unknown spatial phrase")
        angle, strength, radius, _axis, _ = spatial[relation]
        angle = np.radians(angle + rng.normal(0, 8 * (1 - strength / 1000)))
        direction = np.array([np.cos(angle), np.sin(angle)])
        distances = np.abs(direction) @ np.array(extent).T
        gap = max(5, radius / 16 * rng.uniform(0.42, 0.8))
        separation = np.mean(distances) + gap
        # Relative offset learned from pointing. Center the union, keeping
        # unequal extents and a sampled translation of the parent scene.
        positions = [
            middle
            + direction
            * (separation / 2 + sign * (distances[1] - distances[0]) / 4)
            * sign
            for sign in (1, -1)
        ]
    else:
        positions = [middle]
    for group, center in zip(groups, positions, strict=True):
        group["x"], group["y"] = map(round, center.tolist())
    tint = np.rint(np.mean(colors, axis=0) * 0.32 + 17).clip(0, 31).astype(int).tolist()
    return scene(list(groups), 256, tint)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--words", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    args = parser.parse_args()
    if args.words:
        print(" ".join(vocabulary()))
        return
    if not args.text:
        parser.error("enter a prompt")
    z = plan(args.text, args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
