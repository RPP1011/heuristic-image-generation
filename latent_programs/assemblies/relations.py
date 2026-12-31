"""Predict offset AND motif of a hidden high-contrast neighbor, without a hole."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("run/assemblies")
OFF = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y])
K = 64


def dictionary():
    arr = np.array(
        json.loads((ROOT / "trained.json").read_text())["patterns"], np.float32
    )
    arr -= arr.mean(1, keepdims=True)
    return arr / arr.std(1, keepdims=True)


def describe(field, idx, xy, bank):
    offset = (
        4 * np.vstack(([0, 0], OFF))[:, None] + np.indices((4, 4)).reshape(2, 16).T - 2
    )
    y, x = np.moveaxis(xy[:, None, None, :] + offset, 3, 0)
    block = field[idx[:, None, None], y, x].astype("f")
    gray = block.mean(-1)
    gray -= gray.mean(-1, keepdims=True)
    sim = gray @ bank.T / 16
    target = sim[:, 1:].max(-1).argmax(1)
    code = sim.argmax(-1)
    truth = target * K + code[np.arange(len(idx)), 1 + target]
    lum = block[:, 0].mean((1, 2))
    std = gray[:, 0].std(1)
    warm = block[:, 0, :, 0].mean(1) > block[:, 0, :, 2].mean(1)
    local = np.digitize(lum, [8, 16, 24]) * 8 + 2 * np.digitize(std, [1, 3, 6]) + warm
    # Orientation-only control from center gradients.
    center = gray[:, 0].reshape(-1, 4, 4)
    theta = np.arctan2(
        (center[:, 3, :] - center[:, 0, :]).sum(1),
        (center[:, :, 3] - center[:, :, 0]).sum(1),
    )
    simple = (np.floor(theta * 8 / np.pi + 0.5).astype(int) % 16) * 4 + np.digitize(
        std, [1, 3, 6]
    )
    return np.stack([truth, code[:, 0], local, simple], 1)


def observations(data, words):
    field, idx, w, xy, units = data
    ids = {t: i for i, t in enumerate(words)}
    key = np.array([ids.get(t, -1) for t in w])
    sel = np.where(((xy >= 6) & (xy <= 26)).all(1) & (key >= 0))[0]
    bank = dictionary()
    y, t, a, s = np.vstack(
        [
            describe(field, idx[q], xy[q], bank)
            for q in np.array_split(sel, 1 + len(sel) // 2048)
        ]
    ).T
    return {
        "y": y,
        "part": t,
        "local": a,
        "edge": s,
        "word": key[sel],
        "unit": units[sel],
    }


def fit(d, n):
    y = d["y"]
    base = np.bincount(y, minlength=8 * K) + 1.0
    base /= base.sum()
    out = {"base": base}
    for feature, size, prior in [
        ("word", n, 250),
        ("part", K, 600),
        ("local", 32, 600),
        ("edge", 64, 600),
    ]:
        counts = np.bincount(d[feature] * 8 * K + y, minlength=size * 8 * K).reshape(
            size, -1
        )
        prob = counts + prior * base
        out[feature] = np.log(prob / prob.sum(1, keepdims=True) / base).astype("f")
    seen = np.zeros((n, K), bool)
    seen[d["word"], d["part"]] = True
    return dict(**out, seen=seen)


def score(d, w):
    from scipy.special import logsumexp

    from concepts.evaluate import intervals

    names = (
        "prior",
        "word",
        "local",
        "word_local",
        "edge_local_word",
        "edge_local",
        "part_local",
        "part_local_word",
        "reversed",
    )
    loss = {n: [] for n in names}
    for q in np.array_split(np.arange(len(d["y"])), 1 + len(d["y"]) // 2048):
        b = np.log(w["base"])[None]
        word, part, local, edge = [
            w[n][d[n][q]] for n in ("word", "part", "local", "edge")
        ]
        prior = b + np.zeros_like(word)
        shared = b + word + local
        reversed_part = part.reshape(-1, 8, K)[:, ::-1].reshape(-1, 8 * K)
        for n, logits in zip(
            names,
            (
                prior,
                b + word,
                b + local,
                shared,
                shared + edge,
                b + local + edge,
                b + local + part,
                shared + part,
                shared + reversed_part,
            ),
            strict=True,
        ):
            loss[n].append(
                (logsumexp(logits, axis=1) - logits[np.arange(len(q)), d["y"][q]])
                / np.log(2)
            )
    bits = {n: np.concatenate(a) for n, a in loss.items()}
    report = {}
    for key, sel in [
        ("all", np.ones(len(d["y"]), bool)),
        ("novel_pair", ~w["seen"][d["word"], d["part"]]),
    ]:
        delta = {
            n: (v - bits["part_local_word"])[sel]
            for n, v in bits.items()
            if n != "part_local_word"
        }
        report[key] = {
            "n": int(sel.sum()),
            "units": len(np.unique(d["unit"][sel])),
            "terms": len(np.unique(d["word"][sel])),
            "mean_bits_per_row": {n: float(v[sel].mean()) for n, v in bits.items()},
            "equal_word_bits_saved": intervals(delta, d["unit"][sel], d["word"][sel]),
        }
    return report


def evaluate():
    from .data import load

    with np.load(ROOT / "relations.npz") as f:
        w = dict(f)
    results = {
        s: score(observations(load(s), w["words"]), w)
        for s in ("validation", "external")
    }
    (ROOT / "hidden.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
