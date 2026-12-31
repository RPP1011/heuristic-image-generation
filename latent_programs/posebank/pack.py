"""Compile pooled strokes and training-derived relative modes into the PB01 bank."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from struct import pack

import numpy as np
from scipy.spatial.distance import cdist

OUT = Path("run/posebank")
CACHE = Path("cache/posebank")
BASE = Path("run/partfirst/strokes.json")
N = 64
# Seven intermediate samples, offsets expressed in a frame on the chord.
GRID = np.arange(1, 8) / 8
UNIT = 128


def dictionary(paths):
    """Deterministic vector quantizer, trained on subpaths at different scales."""
    examples, weights = [], []
    for k in [4, 8, 16, 24, 32, 48, 63]:
        for start in range(0, N - k, max(1, k // 3)):
            a = paths[:, start : start + k + 1]
            edge = a[:, -1] - a[:, 0]
            i = np.floor(GRID * k).astype(int)
            sub = a[:, i] + (GRID * k - i) * (a[:, i + 1] - a[:, i])
            rel = (sub - a[:, :1]) / np.where(abs(edge) > 1, edge, 1)[:, None] - GRID
            keep = (abs(edge) > 5) & (abs(rel).max(1) < 0.92)
            examples.append(np.stack([rel.real, rel.imag], -1)[keep].reshape(-1, 14))
            weights.append(abs(edge[keep]))
    x = np.concatenate(examples)
    mass = np.concatenate(weights)
    rng = np.random.default_rng(31415)
    codes = np.zeros((48, 14))
    dist = np.full(len(x), np.inf)
    for i in range(1, len(codes)):
        dist = np.minimum(dist, ((x - codes[i - 1]) ** 2).sum(1))
        codes[i] = x[rng.choice(len(x), p=mass * dist / (mass @ dist))]
    for _ in range(24):
        idx = cdist(x, codes, "sqeuclidean").argmin(1)
        for j in range(1, len(codes)):
            hit = idx == j
            if hit.any():
                codes[j] = np.average(x[hit], axis=0, weights=mass[hit])
    return np.rint(codes * UNIT).astype("i1").reshape(-1, 7, 2)


def bindings(paths, codes):
    """Recursively divide a stroke only when no shared shape fits the chord."""
    interpolated = {}
    values = (codes[:, :, 0] + 1j * codes[:, :, 1]) / UNIT
    values = np.pad(values, ((0, 0), (1, 1)))
    for k in range(1, N):
        t = np.arange(1, k) / k
        lo = np.floor(8 * t).astype(int)
        interpolated[k] = (
            t + values[:, lo] + (8 * t - lo) * (values[:, lo + 1] - values[:, lo])
        )

    def encode(a):
        knots = np.round(a.real) + 1j * np.round(a.imag)

        def divide(i, j):
            k = j - i
            if k == 1:
                return [(j, 0)]
            delta = knots[j] - knots[i]
            errors = abs(knots[i] + delta * interpolated[k] - a[i + 1 : j])
            peak = errors.max(1)
            best = (peak + errors.mean(1)).argmin()
            if peak[best] <= 2.25:
                return [(j, int(best))]
            split = i + 1 + int(errors[best].argmax())
            return divide(i, split) + divide(split, j)

        return divide(0, N - 1)

    return [encode(a) for a in paths]


def compile_bank(programs, motions, *, shared=None):
    words = list(programs)
    owners = [w for w in words for p in programs[w]["parts"]]
    raw = np.array([p["points"] for w in words for p in programs[w]["parts"]])
    paths = raw[:, :, 0] + 1j * raw[:, :, 1]
    codes = dictionary(paths) if shared is None else shared
    # Retain no single-word templates. Pruning triggers fresh binding.
    while True:
        layouts = bindings(paths, codes)
        uses = [set() for _ in codes]
        for name, layout in zip(owners, layouts, strict=True):
            for k, cid in layout:
                uses[cid].add(name)
        if shared is not None or all(len(u) >= 2 for u in uses):
            break
        codes = codes[[len(u) >= 2 for u in uses]]
    assert len({c.tobytes() for c in codes}) == len(codes)
    result = bytearray()
    cost = Counter()

    def add(key, b):
        cost[key] += len(b)
        result.extend(b)

    add("header", b"PB01" + bytes([len(codes), len(words)]))
    add("primitives", codes.tobytes())
    it = iter(layouts)
    for word in words:
        p = programs[word]
        name = word.encode()
        modes = np.asarray(motions[word]["modes"])
        assert modes.shape == (2, len(p["parts"]), 4)
        assert np.array_equal(modes, modes.astype("i1"))
        add(
            "names_and_counts",
            bytes([len(name)]) + name + bytes([len(p["parts"]), len(p["contacts"])]),
        )
        for i, part in enumerate(p["parts"]):
            xy = np.rint(part["points"]).astype(int)
            layout = next(it)
            add("placement", bytes([*xy[0], len(layout)]))
            for end, cid in layout:
                add("placement", bytes([end, *xy[end]]))
                add("references", bytes([cid]))
            add("modes", modes[:, i].astype("i1").tobytes())
        for i, end, j, point in p["contacts"]:
            add("contacts", pack("4B", i, end % N, j, point))
    counts = Counter(c for row in layouts for _, c in row)
    assert len(result) == sum(cost.values())
    info = {
        "bytes": len(result),
        "sha256": hashlib.sha256(result).hexdigest(),
        "breakdown": cost,
        "words": len(words),
        "paths": len(paths),
        "primitives": len(codes),
        "references": sum(counts.values()),
        "code_bytes": 3,
        "unshared_bytes": len(result)
        - cost["primitives"]
        - cost["references"]
        + 14 * sum(counts.values()),
        "uses": [
            {"subjects": len(s), "references": counts[i]} for i, s in enumerate(uses)
        ],
    }
    return result, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank, info = compile_bank(
        json.loads(BASE.read_bytes()), json.loads((CACHE / "motions.json").read_bytes())
    )
    (OUT / "bank.bin").write_bytes(bank)
    (OUT / "storage.json").write_text(json.dumps(info, indent=1) + "\n")
    print({k: v for k, v in info.items() if k != "uses"})


if __name__ == "__main__":
    main()
