"""Explain one pixel from layout to intensity. Re-render the strongest alternative."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from codec import GAIN
from planning.model import Planner
from program import tokens


def layout_evidence(prior, p):
    i = p["layout"]
    dist, found = prior.distribution(p["text"])
    j = next(int(t) for t in np.argsort(-dist) if t != i)
    marginal = (prior.layout_count + 1) / (prior.layout_count.sum() + len(dist))
    terms = {}
    for word in found:
        c = prior.word_count[prior.lex[word]]
        lift = (c + 15 * marginal) / (c.sum() + 15) / (marginal + 1e-12)
        terms[word] = float(np.log(lift[i] / lift[j]))
    return {
        "id": i,
        "p": float(dist[i]),
        "other": j,
        "other_p": float(dist[j]),
        "log_prior_odds": float(np.log((marginal[i] + 1e-12) / (marginal[j] + 1e-12))),
        "terms": terms,
        "ignored": sorted(set(tokens(p["text"])) - set(found)),
    }


def trace(m, g, p, r, x, y):
    if not (0 <= x < 128 and 0 <= y < 128):
        raise ValueError("pixel must be inside the 128 by 128 canvas")
    decisions = []
    value = m.prior.layouts[p["layout"], y // 16, x // 16].astype("f") * (31 / 255)
    for n in (8, 16):
        size = 128 // n
        row, col = y // size, x // size
        child = 2 * ((y // (size // 2)) % 2) + (x // (size // 2)) % 2
        decision = m.explain(p, r, n, row, col)
        offset = m.trees[n]["centers"][decision["choice"]["id"]].reshape(4, 3)[child]
        after = (value + offset).clip(0, 31)
        decision.update(
            before=value.tolist(),
            quadrant=["NW", "NE", "SW", "SE"][child],
            delta=offset.tolist(),
            after=after.tolist(),
        )
        decisions.append(decision)
        value = after
    cell = g[y // 4, x // 4]
    np.testing.assert_array_equal(np.rint(value), cell[:3])
    atom, level = map(int, cell[3:])
    detail = m.prior.book[atom, (y % 4) * 4 + x % 4] * GAIN[level]
    pixel = np.rint((cell[:3].astype("f") * (255 / 31) + detail).clip(0, 255)).astype(
        "u1"
    )
    np.testing.assert_array_equal(pixel, m.decode(g).getpixel((x, y)))
    return {
        "pixel": [x, y],
        "layout": layout_evidence(m.prior, p),
        "splits": decisions,
        "rgb5": cell[:3].tolist(),
        "pattern_id": atom,
        "gain_id": level,
        "gain": float(GAIN[level]),
        "detail": float(detail),
        "rgb": pixel.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--pixel", type=int, nargs=2, default=(64, 64), metavar=("X", "Y")
    )
    parser.add_argument("--level", type=int, choices=(8, 16), default=8)
    parser.add_argument("--out", type=Path, default=Path("cache/planning/example"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    m = Planner()
    grid, program, obs = m.generate(args.text, args.seed, inspect=True)
    audit = trace(m, grid, program, obs, *args.pixel)
    chosen = next(s for s in audit["splits"] if s["level"] == args.level)
    n, y, x, k = [chosen[key] for key in ("level", "row", "col")] + [
        chosen["alternative"]["id"]
    ]
    changed = deepcopy(program)
    changed["splits"][str(n)][y][x] = k
    fixed = m.replay(changed)
    resampled, _, _ = m.generate(args.text, args.seed, force={(n, y, x): k})
    for label, g in [("sample", grid), ("fixed", fixed), ("resampled", resampled)]:
        m.decode(g).save(args.out / (label + ".png"))
    audit["intervention"] = {
        "level": n,
        "row": y,
        "col": x,
        "alternative": k,
        "cells_changed_fixed": int(np.any(grid != fixed, axis=-1).sum()),
        "cells_changed_resampled": int(np.any(grid != resampled, axis=-1).sum()),
    }
    for name, obj in [("program", program), ("trace", audit)]:
        (args.out / (name + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    print(audit["intervention"])


if __name__ == "__main__":
    main()
