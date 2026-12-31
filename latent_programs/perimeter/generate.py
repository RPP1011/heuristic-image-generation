"""Compile scene constraints using alternative frozen pose lexicons."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from confluence.generate import constraints as original
from confluence.generate import save
from confluence.joint import vocabulary as prior
from harmonics.generate import solve_program as original_solve
from harmonics.generate import upgrade

from .data import MODES, ROOT
from .light import attach, condition, reference


@lru_cache(8)
def vocabulary(mode="leader", lessons=True):
    if mode not in MODES:
        raise ValueError("Unknown outline intervention")
    old = prior(lessons)
    if mode == "previous":
        return old
    folder = ROOT if mode == "leader" else ROOT / mode
    out = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with np.load(folder / (phase + ".npz")) as f:
            for name, state, ids in zip(
                f["words"], f["params"], f["bindings"], strict=True
            ):
                w = str(name)
                out[w].append((state, ids, old[w][len(out[w])][2]))
    assert {w: len(rows) for w, rows in out.items()} == {
        w: len(rows) for w, rows in old.items()
    }
    return dict(out)


def constraints(prompt, seed=23, lessons=True, *, mode="leader"):
    vocab = vocabulary("leader" if mode == "relit" else mode, lessons)
    p, m = original(prompt, seed, lessons, lexicon=vocab)
    if mode == "relit":
        p = attach(p, reference(m, vocab))
    p = upgrade(p, m, seed, lessons)
    return {**p, "method": "linked"}, {**m, "encoder": mode}


def solve_program(p):
    return original_solve(condition(p))


def plan(prompt, seed=23, lessons=True, *, mode="leader"):
    return solve_program(constraints(prompt, seed, lessons, mode=mode)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--mode", choices=(*MODES, "relit"), default="leader")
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
