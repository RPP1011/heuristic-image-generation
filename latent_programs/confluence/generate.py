"""Compile prompt or editable spatial observations into a single scene code."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from affinity.generate import subject
from pigments.generate import paint, swatches
from tableau.grammar import parse, place

from .code import decode
from .field import infer
from .joint import infer as sample
from .joint import vocabulary


def ambient_shift(observed, reference):
    def rim(a):
        exterior = np.ones((16, 16), bool)
        exterior[2:-2, 2:-2] = False
        return a[exterior].mean(0)

    return 0.25 * (rim(observed) - rim(reference)) * 31 / 255


def constraints(prompt, seed=23, lessons=True, *, mode="light", lexicon=None):
    if mode not in {"light", "coupled"}:
        raise ValueError("Choose light or coupled")
    vocab = vocabulary(lessons) if lexicon is None else lexicon
    names, edges = parse(prompt, vocab)
    words = [e.noun for e in names]
    choices, (who, which), probs = sample(
        words, seed, vocab, independent=mode == "light"
    )
    common = vocab[who][which][2]
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    environment = np.rint(
        (common * (exposure * 31 / 255) + tint).clip(0, 31) * 256
    ).astype(int)
    anchors = []
    metadata = []
    for i, (name, (k, local, weights)) in enumerate(zip(names, choices, strict=True)):
        state, ids, ctx = vocab[name.noun][k]
        light = ambient_shift(common, ctx)
        # Use the prior's sparse local measurements and region associations.
        # Only the parser and the measurement step see the reliability field.
        g, _, _ = subject(
            (state, None, ids), local, bool(edges), exposure, tint + light
        )
        if name.color:
            paint(g, swatches()[name.noun][name.color]["rgb"])
        anchors.append(g)
        metadata.append(
            {
                **vars(name),
                "pose": k,
                "id": i + 1,
                "probabilities": weights,
                "shift": light.tolist(),
            }
        )
    place(anchors, names, edges)
    nodes = []
    for g in anchors:
        coords = {k: g[k] for k in ("x", "y", "width", "height", "angle")}
        coords["points"] = [
            [p["x"], p["y"], r, p["type"], *p["rgb"], *p["gain"]]
            for p, r in zip(g["parts"], g["regions"], strict=True)
            if p["opacity"] >= 16
        ]
        nodes.append(coords)
    return {"ambient": environment.tolist(), "nodes": nodes}, {
        "entities": metadata,
        "relations": [[a + 1, r, b + 1] for a, r, b in edges],
        "mode": mode,
        "environment": [who, which],
        "environment_probabilities": probs,
    }


def plan(prompt, seed=23, lessons=True, **options):
    return infer(constraints(prompt, seed, lessons, **options)[0])


def save(folder, z, problem=None, bindings=None):
    folder.mkdir(exist_ok=True, parents=True)
    for key, item in [("state", z), ("problem", problem), ("bindings", bindings)]:
        if item is not None:
            (folder / (key + ".json")).write_text(
                json.dumps(item, separators=(",", ":")) + "\n"
            )
    Image.fromarray(decode(z)).save(folder / "image.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--mode", choices=["light", "coupled"], default="light")
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--problem", type=Path)
    src.add_argument("--state", type=Path)
    src.add_argument("--words", action="store_true")
    opts = parser.parse_args()
    if sum(map(bool, [opts.words, opts.prompt, opts.state, opts.problem])) != 1:
        parser.error("Provide one prompt, --problem, --state or --words.")
    try:
        if opts.words:
            print(" ".join(sorted(vocabulary())))
        elif opts.state:
            save(opts.out, json.loads(opts.state.read_text()))
        elif opts.problem:
            problem = json.loads(opts.problem.read_text())
            save(opts.out, infer(problem), problem)
        else:
            problem, meta = constraints(opts.prompt, opts.seed, mode=opts.mode)
            save(opts.out, infer(problem), problem, meta)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
