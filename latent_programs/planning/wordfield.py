"""Intervene in layout and refinement weights using no new data or fitting."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax

from planning import intent
from planning.model import Planner

OUT = Path("cache/planning/wordfield")
NOUNS = (
    "giraffe",
    "horse",
    "zebra",
    "elephant",
    "airplane",
    "train",
    "banana",
    "cat",
    "bus",
    "clock",
)


def field(prior, prompt, seed):
    """A mixture of word-linked layout weights with contrast across each row."""
    p, words = prior.distribution(prompt)
    if not words:
        raise ValueError("no known prompt terms")
    prior_p, _ = prior.distribution("")
    # Discourage high-lift singleton layouts and deviate from the common center bias.
    n = prior.layout_count.astype(float)
    lift = np.clip(p / (prior_p + 1e-12), 0.1, 8)
    pi = p * lift * n / (n + 60)
    pi = pi / pi.sum()
    layouts = prior.layouts.astype(float)
    mu = np.einsum("i,ijkl->jkl", pi, layouts)
    marginal = np.einsum("i,ijkl->jkl", prior_p, layouts)

    def residual(x):
        return x - x.mean(axis=1, keepdims=True)

    # Learn departures from the average row-constant background and subject bias.
    change = residual(mu - marginal)
    change = 0.8 * change + 0.2 * change[:, ::-1]
    # Mix coordinates with the same random stream across prompts.
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(pi), size=6, p=pi)
    variation = layouts[ids].mean(0) - mu
    canvas = (
        mu.mean(axis=1, keepdims=True)
        + 1.65 * (mu.mean(axis=1, keepdims=True) - marginal.mean(axis=1, keepdims=True))
        + residual(mu)
        + 2.8 * change
        + variation
    )
    canvas = np.rint(canvas).clip(0, 255).astype(np.uint8)
    trace = {
        "words": words,
        "layouts": ids.tolist(),
        "effective_count": float(1 / (pi @ pi)),
        "evidence": [[int(j), float(pi[j])] for j in pi.argsort()[-6:][::-1]],
    }
    return canvas, trace


def _local(m, canvas):
    """Share immutable weights, keeping the temporary root local to this call."""
    local = copy(m)
    local.prior = copy(m.prior)
    local.prior.layouts = m.prior.layouts.copy()
    root = np.asarray(canvas)
    if (
        root.shape != (8, 8, 3)
        or root.dtype.kind not in "ui"
        or root.min() < 0
        or root.max() > 255
    ):
        raise ValueError("invalid root bytes")
    local.prior.layouts[0] = root
    return local


def generate(m, prompt, seed=0, *, guided=True):
    """Change only the root and conditional split sampling, reuse frozen decoder."""
    canvas, trace = field(m.prior, prompt, seed)
    doc = intent.plan(m.w["intent"], [prompt])
    rng = np.random.default_rng(seed)
    rng.random()  # layout draw consumed by Planner
    offsets = {}
    for n in (8, 16):
        large = np.array(
            Image.fromarray(canvas).resize((n * 2, n * 2), Image.Resampling.BICUBIC),
            float,
        )
        parts = large.reshape(n, 2, n, 2, 3).transpose(0, 2, 1, 3, 4)
        offsets[n] = (parts - parts.mean(axis=(2, 3), keepdims=True)).reshape(
            n, n, 12
        ) * (31 / 255)

    def intervene(n, y, x, p):
        # Compare every learned child contrast against the root's interpolated slope.
        centers = m.trees[n]["centers"]
        delta = offsets[n][y, x]
        err = np.square(delta[:, None] - centers[None]).mean(2)
        extra = {n: tuple(np.repeat(a, len(y), axis=0) for a in doc[n])}
        votes = intent.vote(m.w["intent"], n, extra, y, x)
        adjusted = softmax(
            np.log(np.maximum(p, 1e-30)) + 2.2 * votes - 0.62 * np.log1p(err), axis=1
        )
        return np.minimum(
            127, (rng.random(len(y))[:, None] > adjusted.cumsum(1)).sum(1)
        )

    g, program, _ = _local(m, canvas).generate(
        prompt, seed, layout=0, couple_to=intervene if guided else None
    )
    record = {
        "root_rgb": canvas.tolist(),
        "splits": program["splits"],
        "atoms": program["atoms"],
        "prompt": prompt,
        "seed": seed,
        "guided": guided,
        "trace": trace,
    }
    np.testing.assert_array_equal(g, replay(m, record))
    return g, record


def replay(m, record):
    """Read the explicit RGB root and discrete IDs, without consulting words."""
    return _local(m, record["root_rgb"]).replay(
        {"layout": 0, "splits": record["splits"], "atoms": record["atoms"]}
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="a giraffe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    m = Planner()
    grid, record = generate(m, a.prompt, a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    m.decode(grid).save(a.out / "generated.png")
    (a.out / "program.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
