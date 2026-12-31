"""Compile a word or a relative phrase and seed to editable scene coordinates."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from discovery.generate import parse
from discovery.geometry import body, component, decode, scene

ROOT = Path("run/quality")
DIRECTIONS = Path("run/discovery/spatial.json")


@lru_cache(maxsize=2)
def vocabulary(lessons=True):
    out = {}
    for name in ["base", "lessons"] if lessons else ["base"]:
        with np.load(ROOT / (name + ".npz")) as f:
            for word, params in zip(f["words"], f["params"], strict=True):
                if word in out:
                    raise ValueError("cannot overwrite the base vocabulary")
                out[str(word)] = params
    return out


def realize(params, rng, pair):
    # The mode draw, correlated lighting and all geometric variation are
    # resolved before rendering. Only the explicit program reaches decode.
    state = params[rng.choice(2, p=[0.56, 0.44])].astype("f")
    h, w = state.shape[:2]
    sigma = state[..., 8]
    lighting = cv2.resize(
        rng.normal(size=(5, 5)).astype("f"), (w, h), interpolation=cv2.INTER_CUBIC
    )
    exposure = rng.uniform(0.91, 1.09)
    tint = rng.normal(0, 0.52, 3)
    color = (
        state[..., 1:4] * exposure
        + tint
        + (lighting * (0.2 + sigma * 0.055))[..., None]
    )
    color = np.rint(color.clip(0, 31)).astype(int)
    gain = np.rint((state[..., 4:7] * exposure).clip(-31, 31)).astype(int)
    # An estimate of subject support learned across aligned pointed views.
    support = state[..., 7] / 31
    alpha = np.clip((support - 0.18) / 0.38, 0, 1)
    core = np.argwhere(alpha >= 0.55)
    if len(core) < 8:
        core = np.argwhere(alpha > 0)
    if not len(core):
        raise ValueError("Empty foreground")
    lo, hi = core.min(0), core.max(0)
    size = (hi - lo + 1)[::-1] * 4
    center = (lo + hi + 1)[::-1] * 2
    scale = (105 if pair else 190) / max(83, max(size))
    scale = min(1.08 if pair else 1.72, scale)
    parts = []
    for y, x in np.argwhere(alpha > 0):
        part = component(
            state[y, x, 0],
            4 * x + 2 - center[0],
            4 * y + 2 - center[1],
            4,
            4,
            0,
            color[y, x],
            gain[y, x],
            round(31 * float(alpha[y, x])),
        )
        if part["opacity"]:
            parts.append(part)
    group = body(0, 0, parts)
    group.update(
        join=True,
        angle=int(rng.integers(-3, 4)),
        width=round(100 * scale * rng.uniform(0.96, 1.04)),
        height=round(100 * scale * rng.uniform(0.96, 1.04)),
    )
    extent = size * np.array([group["width"], group["height"]]) / 100
    # Infer a field behind the foreground by spatially pooling context color.
    # This filling rule has no access to a photograph at generation time.
    ctx = (1 - np.clip(support * 2, 0, 1)) ** 2
    base = (ctx[..., None] * color).sum((0, 1)) / max(ctx.sum(), 0.001)

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), 2.5)

    field = (blur(color * ctx[..., None]) + 0.045 * base) / (
        blur(ctx)[..., None] + 0.045
    )
    return group, extent, cv2.resize(field, (32, 32), interpolation=cv2.INTER_AREA)


def surroundings(fields, rng):
    # Separate, editable background. Project shared scene illuminance onto
    # each gradient direction, with the same motif dictionary as the subjects.
    from discovery.geometry import basis

    bank = basis()[0].reshape(64, 16)
    field = np.mean(fields, axis=0)
    y, x = np.indices((4, 4), dtype="f") - 1.5
    dy, dx = np.gradient(field, axis=(0, 1))
    slopes = (
        dx[:, :, None, :] * x.ravel()[:, None] + dy[:, :, None, :] * y.ravel()[:, None]
    ) / 4
    choices = (slopes.mean(-1) @ bank.T).argmax(2)
    strength = np.rint((slopes * bank[choices][..., None]).mean(2)).astype(int)
    color = np.rint(field + rng.normal(0, 0.25, (32, 32, 1))).clip(0, 31).astype(int)
    parts = [
        component(
            choices[i, j],
            j * 8 - 124,
            i * 8 - 124,
            8,
            8,
            0,
            color[i, j],
            strength[i, j],
        )
        for i, j in np.ndindex(32, 32)
    ]
    return body(128, 128, parts)


def place(groups, sizes, relation, rng):
    middle = 128 + rng.integers(-6, 7, 2)
    if relation:
        angles = json.loads(DIRECTIONS.read_text())
        if relation not in angles:
            raise ValueError("Unknown direction")
        angle, strength, radius, _, _ = angles[relation]
        a = np.radians(angle + rng.normal(0, 8 * (1 - strength / 1000)))
        direction = np.array([np.cos(a), np.sin(a)])
        lengths = np.abs(direction) @ np.array(sizes).T
        gap = max(5, radius / 16 * rng.uniform(0.42, 0.8))
        dist = lengths.mean() + gap
        pos = [
            middle + direction * (s * dist / 2 + (lengths[1] - lengths[0]) / 4)
            for s in (1, -1)
        ]
    else:
        pos = [middle]
    for g, p in zip(groups, pos, strict=True):
        g["x"], g["y"] = map(round, p.tolist())


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    vocab = vocabulary(lessons)
    words, relation = parse(prompt, vocab)
    rng = np.random.default_rng(seed)
    groups, sizes, fields = zip(
        *(realize(vocab[w], rng, bool(relation)) for w in words), strict=True
    )
    place(groups, sizes, relation, rng)
    program = scene([surroundings(fields, rng), *groups], 256)
    if corrected:
        program["readout"] = "phase5"
    return program


def main(planner=plan):
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    z = planner(args.prompt, args.seed, corrected=args.corrected)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
