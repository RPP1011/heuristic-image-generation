"""Join the three independent evaluations without selecting a pose for any noun."""

import json

import numpy as np

from partfirst.fetch import DEVELOPMENT, FRESH

from .pack import OUT
from .plates import PANELS, order


def named():
    raw = json.loads((OUT / "guesses.json").read_bytes())
    names = {}
    for i, seed in PANELS:
        names[i] = dict(zip(order(seed), raw[str(i)], strict=True))
    return names


def summary(words, novelty, readout):
    def paired(data):
        x = np.array(data)
        draws = np.random.default_rng(2397).integers(len(x), size=(10000, len(x)))
        return {
            "total": int(x.sum()),
            "cells": int(x.size),
            "two_or_more": int((x.sum(1) >= 2).sum()),
            "ci95": np.percentile(x[draws].mean((1, 2)), [2.5, 97.5]).round(5).tolist(),
        }

    passes, comparable, classified = (
        np.array([[fn(w, i) for i in range(1, 5)] for w in words])
        for fn in [
            lambda w, i: novelty[w][i]["pass"],
            lambda w, i: novelty[w][i]["observed_pass"] is True,
            lambda w, i: readout[w]["bank"][i]["hit"],
        ]
    )
    return {
        "nouns": len(words),
        "changed": paired(passes),
        "named": paired(classified),
        "joint": paired(passes & classified),
        "strict": paired(passes & classified & comparable),
    }


def main():
    novelty = json.loads((OUT / "novelty.json").read_bytes())["words"]
    readout = json.loads((OUT / "readout.json").read_bytes())["per_word"]
    guesses = named()
    clean = lambda x: x.lower().strip().replace("-", " ")
    hits = {i: {w: clean(g[w]) == clean(w) for w in FRESH} for i, g in guesses.items()}
    both = [w for w in FRESH if all(hits[i][w] for i in (1, 3))]
    changed = [w for w in both if all(novelty[w][i]["pass"] for i in (1, 3))]
    strict = [
        w
        for w in changed
        if all(novelty[w][i]["observed_pass"] is True for i in (1, 3))
    ]
    both_readers = [
        w for w in strict if all(readout[w]["bank"][i]["hit"] for i in (1, 3))
    ]
    report = {
        "development": summary(DEVELOPMENT, novelty, readout),
        "fresh": summary(FRESH, novelty, readout),
        "blind": {
            "counts": {i: sum(h.values()) for i, h in hits.items()},
            "both": both,
            "both_changed": changed,
            "both_strict": strict,
            "both_strict_and_reader": both_readers,
            "predictions": guesses,
        },
    }
    (OUT / "joint.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["fresh"])
    print({k: v for k, v in report["blind"].items() if k != "predictions"})
    for w in FRESH:

        def label(i, w=w):
            q = novelty[w][i]
            return "".join(
                "✓" if b else "-"
                for b in [
                    hits[i][w],
                    readout[w]["bank"][i]["hit"],
                    q["pass"],
                    q["observed_pass"],
                ]
            )

        print(f"{w:12}", label(1), label(3), guesses[1][w], guesses[3][w])


if __name__ == "__main__":
    main()
