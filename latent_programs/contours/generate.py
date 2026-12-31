"""A term and seed draw a pose and material field in the common editable space."""

import hashlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from discovery.generate import parse
from discovery.geometry import body, component, scene
from quality.generate import main, place

ROOT = Path("run/contours")


@lru_cache(maxsize=2)
def vocabulary(lessons=True):
    result = {}
    for phase in ["base", "lessons"] if lessons else ["base"]:
        modes = defaultdict(list)
        with np.load(ROOT / (phase + ".npz")) as f:
            for name, state, ctx in zip(
                f["words"], f["params"], f["contexts"], strict=True
            ):
                modes[str(name)].append((state, ctx))
        if result.keys() & modes.keys():
            raise ValueError("lesson overwrote a term")
        result.update(modes)
    return result


def draw(word, seed, occurrence, modes):
    # Stable draws for the same entity under spatial prompt reversal.
    key = hashlib.sha256(f"{seed}/{word}/{occurrence}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
    # Earlier modes have stronger evidence or lower registration cost.
    mass = 0.81 ** np.arange(len(modes))
    index = int(rng.choice(len(modes), p=mass / mass.sum()))
    return index, rng


def environment(contexts, exposure, tint):
    # One scene field. Combine the illumination of all contributors and
    # use at each cell the motif with the strongest local contrast.
    states = np.stack(contexts).astype("f")
    colors = states[..., 1:4].mean(0)
    colors = np.rint(colors * exposure + tint).clip(0, 31)
    i, j = np.indices(colors.shape[:2])
    k = np.linalg.norm(states[..., 4:7], axis=3).argmax(0)
    codes = states[k, i, j, 0]
    amps = np.rint(states[k, i, j, 4:7] * exposure * 0.73).clip(-31, 31)
    return body(
        128,
        128,
        [
            component(
                codes[y, x], x * 8 - 124, y * 8 - 124, 8, 8, 0, colors[y, x], amps[y, x]
            )
            for y, x in np.ndindex(32, 32)
        ],
    )


def realize(state, rng, pair, exposure, tint):
    state = state.astype("f")
    alpha = state[..., 7].astype(int)
    core = np.argwhere(alpha >= 16)
    if not len(core):
        raise ValueError("Empty foreground")
    lo, hi = core.min(0), core.max(0)
    center = 2 * (lo + hi + 1)[::-1]
    size = 4 * (hi - lo + 1)[::-1]
    scale = (106 if pair else 198) / max(max(size), 98)
    # Spatially correlated variation scaled by inter-view dispersion.
    bias = cv2.resize(
        rng.normal(0, 1, (4, 4)).astype("f"),
        alpha.shape[::-1],
        interpolation=cv2.INTER_CUBIC,
    )
    rgb = np.rint(
        state[..., 1:4] * exposure + tint + (0.034 * state[..., 8] * bias)[..., None]
    ).clip(0, 31)
    gains = np.rint(state[..., 4:7] * exposure).clip(-31, 31)
    group = body(
        0,
        0,
        [
            component(
                state[y, x, 0],
                4 * x + 2 - center[0],
                4 * y + 2 - center[1],
                4,
                4,
                0,
                rgb[y, x],
                gains[y, x],
                alpha[y, x],
            )
            for y, x in np.argwhere(alpha > 0)
        ],
    )
    group.update(
        join=True,
        angle=int(rng.integers(-3, 4)),
        width=round(scale * rng.uniform(96, 104)),
        height=round(scale * rng.uniform(96, 104)),
    )
    extent = size * np.array([group["width"], group["height"]]) / 100
    return group, extent


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    vocab = vocabulary(lessons)
    words, relation = parse(prompt, vocab)
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    groups, sizes, contexts = [], [], []
    for i, word in enumerate(words):
        modes = vocab[word]
        index, local = draw(word, seed, words[:i].count(word), modes)
        state, ctx = modes[index]
        group, extent = realize(state, local, bool(relation), exposure, tint)
        groups.append(group)
        sizes.append(extent)
        contexts.append(ctx)
    place(groups, sizes, relation, rng)
    z = scene([environment(contexts, exposure, tint), *groups], 256)
    if corrected:
        z["readout"] = "phase5"
    return z


if __name__ == "__main__":
    main(plan)
