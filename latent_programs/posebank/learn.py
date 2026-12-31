"""Learn two coupled directions of within-drawing variation for each stroke program."""

import json
from pathlib import Path

import numpy as np

from partfirst.strokes import features, match, prepare

TRAIN = Path("cache/partfirst/train.json")
BASE = Path("run/partfirst/strokes.json")
OUTPUT = Path("cache/posebank/motions.json")
MIN_SUPPORT = 4


def complex_points(paths):
    return paths[..., 0] + 1j * paths[..., 1]


def relative(reference, observed, confidence):
    """Remove the global similarity, then fit a similarity about each local center.

    Coordinates are complex numbers x + iy, with positive y down the page.
    Estimate scale by the ratio of RMS radii to avoid shrinking noisy matches.
    """
    a, b = map(complex_points, (reference, observed))
    weights = confidence / confidence.sum()
    origin_a = weights @ a.mean(1)
    origin_b = weights @ b.mean(1)
    x, y = a - origin_a, b - origin_b
    dot = weights @ (x.conj() * y).mean(1)
    xx = weights @ (abs(x) ** 2).mean(1)
    yy = weights @ (abs(y) ** 2).mean(1)
    if min(xx, yy) < 1 or abs(dot) < 0.55 * np.sqrt(xx * yy):
        return None
    aligned = origin_a + np.sqrt(xx / yy) * np.exp(-1j * np.angle(dot)) * y
    shift = aligned.mean(1) - a.mean(1)
    u, v = a - a.mean(1, keepdims=True), aligned - aligned.mean(1, keepdims=True)
    turn = np.angle((u.conj() * v).mean(1), deg=True)
    dilation = 50 * np.log((abs(v) ** 2).mean(1) / (abs(u) ** 2).mean(1))
    return np.column_stack([shift.real, shift.imag, turn, dilation])


def estimate(reference, feat, drawing):
    """Pick a single reflection and a one-to-one set of stroke correspondences."""
    target = prepare(drawing)
    best = 0
    keep = None
    for sign in (1, -1):
        trial = target * [sign, 1]
        matches = []
        for i, j, q, rev, phase in match(trial, feat):
            if q < 0.28 or feat[2][i] < 1:
                continue
            line = np.roll(trial[j, ::-1] if rev else trial[j], phase, axis=0)
            v = complex_points(line - line.mean(0))
            radius = np.sqrt(np.mean(abs(v) ** 2))
            if radius < 1:
                continue
            # Reject pairs without a plausible local similarity.
            u = complex_points(feat[1][i])
            if abs(np.mean(u.conj() * v)) < 0.68 * feat[2][i] * radius:
                continue
            weight = q * np.sqrt(min(feat[3][i], 450) + 32)
            matches.append((i, line, weight, j))
        if len(matches) < 2:
            continue
        ids, lines, weights, indices = map(np.array, zip(*matches))
        score = weights.sum()
        if score > best:
            result = relative(reference[ids], lines, weights)
            if result is not None:
                best = score
                keep = ids, result, indices, sign
    return keep


def axes(rows, radii):
    """Joint PCA in units approximating endpoint motion, with support shrinkage."""
    support = np.isfinite(rows[:, :, 0]).sum(0)
    active = support >= MIN_SUPPORT
    modes = np.zeros((2, len(radii), 4), int)
    evidence = []
    if active.sum() < 2:
        return modes, evidence

    # Center *each part* over observations, then fill gaps with zero residual.
    # Restrict to drawings with at least two supported parts observed jointly.
    use = np.isfinite(rows[:, active, 0]).sum(1) >= 2
    data = rows[use][:, active]
    count = np.isfinite(data[..., 0]).sum(0)
    if len(data) < MIN_SUPPORT or (count >= MIN_SUPPORT).sum() < 2:
        return modes, evidence
    # Iteratively prune marginal slots, which can lose evidence when rows drop.
    if count.min() < MIN_SUPPORT:
        reduced = rows.copy()
        reduced[:, np.flatnonzero(active)[count < MIN_SUPPORT]] = np.nan
        return axes(reduced, radii)
    bounds = np.array([36, 36, 42, 48])
    data = data.clip(-bounds, bounds)
    residual = np.nan_to_num(data - np.nanmean(data, axis=0))
    arm = radii[active].clip(34, 76)
    units = np.column_stack([np.ones((len(arm), 2)), np.deg2rad(arm), arm / 100])
    weighted = residual * units * np.minimum(1.7, np.sqrt(len(data) / count))[:, None]
    matrix = weighted.reshape(len(data), -1)
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    for j in range(len(s)):
        if len(evidence) == 2 or s[j] < 2 * np.sqrt(len(data)):
            break
        # A single outlying example must not define a pose direction.
        effective = 1 / (u[:, j] ** 4).sum()
        if effective < 2.5:
            continue
        direction = vt[j] * np.sign(vt[j, np.argmax(abs(vt[j]))])
        unit = direction.reshape(-1, 4) / units
        amplitude = 1.65 * s[j] / np.sqrt(len(data) - 1)
        # A common multiplier preserves relative movements across parts.
        ratio = max(1, np.max(abs(amplitude * unit) / [21, 21, 24, 24]))
        mode = np.rint(amplitude * unit / ratio).astype(int)
        if not np.any(mode):
            continue
        modes[len(evidence), active] = mode
        evidence.append(
            {
                "joint_rows": len(data),
                "effective_rows": round(float(effective), 3),
                "variance_share": round(float(s[j] ** 2 / (s**2).sum()), 5),
            }
        )
    return modes, evidence


def learn(program, drawings):
    reference = np.array([p["points"] for p in program["parts"]], float) - 127.5
    feat = features(reference)
    rows = np.full((len(drawings), len(reference), 4), np.nan)
    provenance = [None] * len(drawings)
    for d, drawing in enumerate(drawings):
        if len(reference) < 2 or len(drawing) < 2:
            continue
        result = estimate(reference, feat, drawing)
        if result is None:
            continue
        ids, transforms, indices, sign = result
        rows[d, ids] = transforms
        provenance[d] = {
            "reflected": sign == -1,
            "matches": np.column_stack([ids, indices]).tolist(),
        }
    modes, evidence = axes(rows, feat[2])
    observed = [
        [v.round(4).tolist() if np.isfinite(v[0]) else None for v in row]
        if match_info
        else None
        for row, match_info in zip(rows, provenance)
    ]
    return {
        "modes": modes.tolist(),
        "support": np.isfinite(rows[..., 0]).sum(0).tolist(),
        "evidence": evidence,
        "observed": observed,
        "correspondences": provenance,
    }


def main():
    programs = json.loads(BASE.read_text())
    train = json.loads(TRAIN.read_text())
    assert set(train) == set(programs) and all(len(x) == 48 for x in train.values())
    bank = {noun: learn(p, train[noun]) for noun, p in programs.items()}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(bank, separators=(",", ":"), allow_nan=False) + "\n")
    print(
        "Programs by active mode count (0/1/2)",
        np.bincount([len(x["evidence"]) for x in bank.values()], minlength=3),
    )


if __name__ == "__main__":
    main()
