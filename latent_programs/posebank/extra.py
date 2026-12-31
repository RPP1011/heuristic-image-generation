"""Two further unlabelled panels covering the other pair of mixtures."""

import json

import numpy as np

from partfirst.plates import FRESH, WORDS, render_sheet

from .pack import CACHE, OUT
from .plates import order

EXTRA = [(2, 13314), (4, 19428)]


def main():
    names = list(json.loads((OUT / "sections.json").read_text()))
    bank = np.load(CACHE / "renders.npz")["bank"]
    bank[[WORDS.index(w) for w in names]] = np.fromfile(
        CACHE / "sections.gray", dtype="u1"
    ).reshape(-1, 5, 128, 128)
    for i, seed in EXTRA:
        for page in range(2):
            ids = range(26 * page, 26 * (page + 1))
            images = [bank[WORDS.index(order(seed)[k]), i] for k in ids]
            render_sheet(images, [str(k + 1) for k in ids], 7).save(
                CACHE / f"sheet{i}{page}.png"
            )
    guesses = OUT / "extra-guesses.json"
    if not guesses.exists():
        return
    raw = json.loads(guesses.read_text())
    mapping = {i: dict(zip(order(seed), raw[str(i)], strict=True)) for i, seed in EXTRA}

    def score(words):
        hits = {
            i: [w for w in words if m[w].lower().strip().replace("-", " ") == w]
            for i, m in mapping.items()
        }
        return {
            "total": len(words),
            "counts": {i: len(v) for i, v in hits.items()},
            "both": [w for w in words if w in hits[2] and w in hits[4]],
        }

    report = {"fresh": score(FRESH), "split": score([w for w in names if w in FRESH])}
    # Exploratory intersection on unchanged programs. The seven split
    # subjects never underwent a four-way naming check on one bank.
    comparable = [w for w in FRESH if w not in names]
    blind = json.loads((OUT / "joint.json").read_text())["blind"]
    novelty = json.loads((OUT / "novelty.json").read_text())["words"]
    every = [
        w for w in comparable if w in blind["both"] and w in report["fresh"]["both"]
    ]
    strict = [
        w
        for w in every
        if all(r["pass"] and r["observed_pass"] is True for r in novelty[w][1:])
    ]
    report["unchanged_programs"] = {
        "n": len(comparable),
        "all_named": every,
        "all_named_and_strict": strict,
    }
    print(report)
    (OUT / "extra.json").write_text(
        json.dumps(dict(**report, predictions=mapping), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
