"""Generate a single editable field or replay a saved grid through the same decoder."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from confluence.generate import constraints as original
from confluence.generate import save
from confluence.joint import vocabulary

from .data import OPTIONS, ROOT
from .field import infer


@lru_cache(2)
def summaries(lessons=True):
    values = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with np.load(ROOT / (phase + ".npz")) as f:
            for w, s in zip(f["words"], f["statistics"], strict=True):
                values[str(w)].append(s)
    return dict(values)


def upgrade(problem, meta, seed, lessons=True):
    name, pose = meta["environment"]
    stats = summaries(lessons)[name][pose]
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    h = np.rint((stats * (exposure * 31 / 255) + tint).clip(0, 31) * 256).astype(int)
    return {**problem, "ambient": h.tolist()}


def constraints(prompt, seed=23, lessons=True, *, mode="linked"):
    if mode not in OPTIONS:
        raise ValueError("Unknown intervention")
    p, m = original(prompt, seed, lessons)
    if mode in {"context", "linked"}:
        p = upgrade(p, m, seed, lessons)
    return {**p, "method": mode}, {**m, "intervention": mode}


def solve_program(p):
    mode = p.get("method", "linked")
    if mode not in OPTIONS:
        raise ValueError("Unknown intervention")
    if mode == "prior":
        from confluence.field import infer as before

        return before(p)
    return infer(p, linked=mode == "linked")


def plan(prompt, seed=23, lessons=True, *, mode="linked"):
    return solve_program(constraints(prompt, seed, lessons, mode=mode)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--mode", choices=OPTIONS, default="linked")
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--state", type=Path)
    group.add_argument("--problem", type=Path)
    group.add_argument("--words", action="store_true")
    o = parser.parse_args()
    if sum(map(bool, [o.prompt, o.state, o.problem, o.words])) != 1:
        parser.error("Supply a prompt, saved problem, state or --words")
    try:
        if o.words:
            print(" ".join(sorted(vocabulary())))
        elif o.state:
            save(o.out, json.loads(o.state.read_text()))
        else:
            p, meta = (
                (json.loads(o.problem.read_text()), None)
                if o.problem
                else constraints(o.prompt, o.seed, mode=o.mode)
            )
            save(o.out, solve_program(p), p, meta)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
