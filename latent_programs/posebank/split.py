"""Split singleton pen trajectories and fit relative changes across train sketches."""

import json
from itertools import pairwise

import numpy as np

from partfirst.strokes import features, match, prepare, register, sample
from posebank.learn import BASE, OUTPUT, TRAIN, axes, complex_points, relative

CACHE = OUTPUT.parent
COUNT = 5


def partition(line):
    """Maximize total bend strength under a soft equal-length constraint."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    unit = arc[-1] / COUNT
    if unit < 1:
        raise ValueError("insufficient length")
    i = np.arange(len(line))
    left = line - line[(i - 2).clip(min=0)]
    right = line[(i + 2).clip(max=len(line) - 1)] - line
    norms = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    bend = 1 - (left * right).sum(1) / np.maximum(norms, 1e-8)
    bend[norms < 1e-8] = 0
    length = (arc[None, :] - arc[:, None]) / unit
    score = bend[None, :] - 2.0 * (length - 1) ** 2
    score[(length < 0.5) | ((i[None, :] - i[:, None]) < 3)] = -np.inf
    best = np.full(len(line), -np.inf)
    best[0] = 0
    parents = []
    for _ in range(COUNT):
        options = best[:, None] + score
        parents.append(options.argmax(0))
        best = options.max(0)
    if not np.isfinite(best[-1]):
        raise ValueError("could not form five sections")
    cuts = [len(line) - 1]
    for previous in parents[::-1]:
        cuts.append(int(previous[cuts[-1]]))
    return cuts[::-1]


def sections(line, cuts):
    return np.stack([sample(line[i : j + 1]) for i, j in pairwise(cuts)])


def split(program):
    line = np.asarray(program["parts"][0]["points"], float)
    cuts = partition(line)
    links = [[i, -1, i + 1, 0] for i in range(COUNT - 1)]
    if np.linalg.norm(line[-1] - line[0]) <= 10:
        links.append([COUNT - 1, -1, 0, 0])
    return {
        "parts": [
            {"points": path.round(4).tolist(), "interval": [a, b]}
            for path, a, b in zip(sections(line, cuts), cuts, cuts[1:])
        ],
        "anchor": program["anchor"],
        "contacts": links,
        "cuts": cuts,
    }


def candidates(drawing):
    """Keep original paths plus greedy joins of nearby endpoints, for fitting only."""
    pool = [(line, [k + 1]) for k, line in enumerate(prepare(drawing))]
    result = pool.copy()
    while len(pool) > 1:
        ends = np.stack([line[[0, -1]] for line, _ in pool]).reshape(-1, 2)
        d = np.linalg.norm(ends[:, None] - ends[None, :], axis=2)
        slot = np.arange(len(ends)) // 2
        d[slot[:, None] == slot[None, :]] = np.inf
        a, b = np.unravel_index(d.argmin(), d.shape)
        if d[a, b] > 16:
            break
        # Row-major argmin on this symmetric matrix guarantees a < b.
        y, iy = pool.pop(b // 2)
        x, ix = pool.pop(a // 2)
        if not a % 2:
            x, ix = x[::-1], [-k for k in ix[::-1]]
        if b % 2:
            y, iy = y[::-1], [-k for k in iy[::-1]]
        joined = np.concatenate([x, y])
        pool.append((joined, ix + iy))
        result.append((sample(joined), ix + iy))
    return result


def estimate(base, reference, cuts, drawing):
    curves, provenance = zip(*candidates(drawing))
    feat = features(base[None])
    trials = []
    for sign in (1, -1):
        paths = np.stack(curves) * [sign, 1]
        _, j, score, rev, phase = match(paths, feat)[0]
        if score < 0.22:
            continue
        target = np.roll(paths[j, ::-1] if rev else paths[j], phase, axis=0)
        # Register the entire path first so adjacent sections share endpoints.
        aligned = register(base, target)
        observed = sections(aligned, cuts)
        _, u, ra, la, _ = features(reference)
        _, v, rb, _, _ = features(observed)
        dot = np.abs((complex_points(u).conj() * complex_points(v)).mean(1))
        quality = dot / np.maximum(ra * rb, 1e-8)
        keep = (quality >= 0.65) & (rb >= 1) & (ra >= 1)
        if keep.sum() < 3:
            continue
        weights = quality[keep] * np.sqrt(32 + la[keep])
        values = relative(reference[keep], observed[keep], weights)
        if values is None:
            continue
        info = {
            "signed_pen_ids": provenance[j],
            "reflected": sign == -1,
            "reversed": rev,
            "phase": phase,
            "score": round(score, 5),
        }
        trials.append((score * weights.sum(), keep, values, info))
    return max(trials, default=None, key=lambda t: t[0])


def acquire(program, drawings):
    assert len(drawings) == 48
    output = split(program)
    base = np.asarray(program["parts"][0]["points"], float) - 127.5
    reference = np.asarray([p["points"] for p in output["parts"]]) - 127.5
    rows = np.full((len(drawings), COUNT, 4), np.nan)
    provenance = [None] * len(drawings)
    for k, drawing in enumerate(drawings):
        result = estimate(base, reference, output["cuts"], drawing)
        if result is not None:
            _, keep, values, provenance[k] = result
            rows[k, keep] = values
    modes, evidence = axes(rows, features(reference)[2])
    observed = [
        [v.round(4).tolist() if np.isfinite(v[0]) else None for v in row]
        if info
        else None
        for row, info in zip(rows, provenance)
    ]
    return output, {
        "modes": modes.tolist(),
        "support": np.isfinite(rows[..., 0]).sum(0).tolist(),
        "evidence": evidence,
        "observed": observed,
        "correspondences": provenance,
    }


def main():
    train = json.loads(TRAIN.read_bytes())
    programs, motions = {}, {}
    for word, p in json.loads(BASE.read_bytes()).items():
        if len(p["parts"]) == 1:
            programs[word], motions[word] = acquire(p, train[word])
    assert len(programs) == 7
    CACHE.mkdir(parents=True, exist_ok=True)
    for key, data in (("programs", programs), ("motions", motions)):
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False)
        (CACHE / f"split_{key}.json").write_text(raw + "\n")
    for name, m in motions.items():
        observed = sum(v is not None for v in m["observed"])
        print(
            name, "rows", observed, "support", m["support"], "axes", len(m["evidence"])
        )


if __name__ == "__main__":
    main()
