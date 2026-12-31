"""Photo-excluded visual memory for assigning gestures to spoken words."""

import numpy as np

from .data import CACHE, ROOT
from .features import BASE, SCALE, WORDS

BLOCKS = ["color", "edge", "texture"]
METHODS = [*BLOCKS, "unbalanced", "average", "nearest", "balanced", "shifted"]
VOTE = METHODS.index("balanced")


def load(name):
    with np.load(
        (ROOT if name == "sources" else CACHE) / (name + "-features.npz")
    ) as f:
        return dict(f)


def norm(x):
    return x / np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))


def design(bank, query, reference, *, shift=False):
    groups = []
    for key in BLOCKS:
        x = bank[key][reference].astype("f") / SCALE
        avg = x.mean(0)
        sigma = np.maximum(0.01, x.std(0))
        raw = query[("shift_" if shift else "") + key].astype("f") / SCALE
        groups.append(np.clip((raw - avg) / sigma, -5, 5))
    return [norm(x) for x in groups] + [norm(np.column_stack(groups))]


def vote(sim):
    """Return three summaries, with the largest available neighborhood capped at five."""
    n = sim.shape[1]
    if not n:
        return np.zeros((len(sim), 3), "f")
    best = np.sort(sim, axis=1)[:, ::-1]
    return np.column_stack(
        [sim.mean(1), best[:, 0], sum(best[:, :k].mean(1) for k in (1, 3, 5)) / 3]
    )


def subset(d, mask):
    return {name: data[mask] for name, data in d.items()}


def compare(memory, query, classes, *, shift=False):
    original = np.isin(memory["words"], WORDS[:BASE])
    assert not set(memory["ids"]) & set(query["ids"])
    assert not set(memory["words"]) - set(classes)
    valid = np.array([np.count_nonzero(memory["words"] == w) for w in classes])
    X = design(memory, memory, original)
    Y = design(memory, query, original)
    Z = design(memory, query, original, shift=True) if shift else None
    out = np.zeros(
        (len(query["ids"]), len(classes), len(METHODS) if shift else len(METHODS) - 1),
        "f",
    )
    for i in range(0, len(out), 256):
        rows = slice(i, i + 256)
        local = [b[rows] @ a.T for a, b in zip(X, Y, strict=True)]
        mean = sum(local[:3]) / 3
        if shift:
            displaced = (
                sum(b[rows] @ a.T for a, b in zip(X[:3], Z[:3], strict=True)) / 3
            )
        for j, w in enumerate(classes):
            ix = memory["words"] == w
            for k, m in enumerate(local):
                out[rows, j, k] = vote(m[:, ix])[:, 2]
            out[rows, j, 4:7] = vote(mean[:, ix])
            if shift:
                out[rows, j, 7] = vote(displaced[:, ix])[:, 2]
    return out, valid


def source():
    d = load("sources")
    assert len(d["words"]) == 3052
    old = np.isin(d["words"], WORDS[:BASE])
    assert old.sum() == 2924
    assert not set(d["ids"][old]) & set(d["ids"][~old])
    margins = np.full(len(old), np.nan)
    own = np.full((len(old), 7), np.nan)
    details = {}
    # A new word uses only the frozen base and its own eight observations.
    for key in [*range(-5, 0), *np.flatnonzero(~old).tolist()]:
        if key < 0:
            key += 5
            test = old & (d["folds"] == key)
            train = old & ~test
            words = WORDS[:BASE]
            name = str(key)
        else:
            test = np.arange(len(old)) == key
            w = d["words"][key]
            train = old | ((d["words"] == w) & ~test)
            words = [*WORDS[:BASE], str(w)]
            name = "lesson-" + str(key)
        m = subset(d, train)
        q = subset(d, test)
        out, n = compare(m, q, words)
        details[name] = [int(test.sum()), n.tolist()]
        rows = np.arange(len(out))
        labels = np.array([words.index(w) for w in q["words"]])
        own[test] = out[rows, labels]
        raw = out[:, :BASE, VOTE]
        raw[rows[labels < BASE], labels[labels < BASE]] = np.nan
        raw[:, n[:BASE] == 0] = np.nan
        z = (own[test, VOTE] - np.nanmean(raw, 1)) / np.maximum(
            0.035, np.nanstd(raw, 1)
        )
        margins[test] = np.where(n[labels] > 0, np.clip(z, -2.5, 2.5), 0)
    assert np.isfinite(margins).all() and np.isfinite(own).all()
    np.savez_compressed(
        ROOT / "specificity.npz",
        ids=d["ids"],
        words=d["words"],
        own=own,
        folds=d["folds"],
        methods=METHODS[:-1],
        margin=margins,
    )
    import json

    (ROOT / "counts.json").write_text(json.dumps(details, indent=1) + "\n")
    print("sources", len(old), np.quantile(margins, [0, 0.5, 1]), flush=True)


def forecasts(name):
    bank = load("sources")
    query = load(name)
    out, n = compare(bank, query, WORDS, shift=True)
    assert np.isfinite(out).all() and min(n) > 0
    # Only the pair assignments and row IDs are needed for scoring.
    keep = np.zeros((len(out), len(WORDS)), bool)
    by_photo = {}
    for uid, w in zip(query["ids"], query["words"], strict=True):
        by_photo.setdefault(uid, []).append(WORDS.index(w))
    for i, uid in enumerate(query["ids"]):
        keep[i, by_photo[uid]] = True
    ix, iy = np.nonzero(keep)
    np.savez_compressed(
        ROOT / (name + "-votes.npz"),
        ids=query["ids"],
        words=query["words"],
        positions=query["positions"],
        classes=WORDS,
        methods=METHODS,
        rows=ix,
        cols=iy,
        votes=out[keep],
    )
    print(name, len(query["ids"]), len(ix), flush=True)


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:] or ["sources"]:
        if split == "sources":
            source()
        else:
            forecasts(split)
