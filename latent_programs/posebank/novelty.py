"""Measure relative stroke motion and distance from all training drawings.

Run from latent_programs with the two expansion files in cache/posebank.
The criteria in NOVELTY.md are fixed independently of generated results.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

TRAIN = Path("cache/partfirst/train.json")
EXPANDED = Path("cache/posebank/expanded.json")
MOTION = Path("cache/posebank/motions.json")
PROTOCOL = Path("posebank/NOVELTY.md")
RESULT = Path("run/posebank/novelty.json")
K = np.arange(33)
R = K * 0.1
ANGLES = 512
DAMPING = np.exp(-0.5 * (0.07 * K) ** 2) * np.where(K == 0, 1, np.sqrt(2))
POSE_CUTOFF, FRACTION_CUTOFF, INK_CUTOFF = 0.05, 0.50, 0.20


def points(program):
    xy = np.array([p["points"] for p in program["parts"]], float)
    assert xy.shape == (len(xy), 64, 2) and len(xy) and np.isfinite(xy).all()
    return xy[..., 0] + 1j * xy[..., 1]


def masses(lines):
    w = np.sqrt(np.abs(np.diff(lines, axis=1)).sum(1))
    return w / w.sum() if w.sum() else np.full(len(w), 1 / len(w))


def pose_change(base, target, weights=None):
    """Nested least squares in C. Rotations and scales are complex gains."""
    assert base.shape == target.shape
    w = masses(base) if weights is None else weights / weights.sum()
    x = base - w @ base.mean(1)
    y = target - w @ target.mean(1)
    radius = w @ np.mean(abs(y) ** 2, axis=1)
    if abs(w @ (x * y).mean(1)) > abs(w @ (x.conj() * y).mean(1)):
        x = x.conj()

    # The local regressions use the same handedness as the global one.
    xx = w @ np.mean(abs(x) ** 2, axis=1)
    cov = w @ (x.conj() * y).mean(1)
    global_error = radius - abs(cov) ** 2 / max(xx, 1e-15)
    x = x - x.mean(1)[:, None]
    y = y - y.mean(1)[:, None]
    size = np.mean(abs(x) ** 2, axis=1)
    dot = (x.conj() * y).mean(1)
    local_error = w @ (
        np.mean(abs(y) ** 2, axis=1) - abs(dot) ** 2 / np.maximum(size, 1e-15)
    )
    motion = max(0, global_error - max(0, local_error))
    rms = np.sqrt(motion / max(radius, 1e-15))
    residual = np.sqrt(max(0, local_error) / max(radius, 1e-15))
    fraction = motion / max(global_error, radius * 1e-12, 1e-15)
    passed = (
        np.count_nonzero(w) >= 2 and rms >= POSE_CUTOFF and fraction >= FRACTION_CUTOFF
    )
    return {
        "pose": float(rms),
        "curve_residual": float(residual),
        "pose_fraction": float(fraction),
        "pose_pass": bool(passed),
    }


def spectrum(lines):
    """Polar density with analytic arclength moments, midpoint quadrature.

    Ignore pen-up gaps. Neither pen order, direction nor labels enter the
    descriptor. Maximum quadrature spacing is 0.02 RMS radii.
    """
    a = np.concatenate([v[:-1] for v in lines])
    b = np.concatenate([v[1:] for v in lines])
    valid = abs(b - a) > 0
    if not valid.any():
        raise ValueError("no arc length")
    a, b = a[valid], b[valid]
    middle, length = (a + b) / 2, abs(b - a)
    center = np.average(middle, weights=length)
    radius = np.sqrt(
        np.average(abs(middle - center) ** 2 + length**2 / 12, weights=length)
    )
    n = np.ceil(length / (0.02 * radius)).astype(int)
    idx = np.repeat(np.arange(len(n)), n)
    f = (np.arange(len(idx)) - (np.cumsum(n) - n)[idx] + 0.5) / n[idx]
    pos = ((a - center)[idx] + (b - a)[idx] * f) / radius
    radial = np.exp(-0.5 * ((abs(pos)[:, None] - R) / 0.08) ** 2)
    phase = np.exp(1j * np.angle(pos)[:, None] * K)
    phase[abs(pos) < 1e-10, 1:] = 0
    coefficient = radial.T @ (phase * (length / n)[idx, None]) * DAMPING
    return coefficient / np.linalg.norm(coefficient)


def distances(query, bank):
    """Conservative lower bounds on nearest continuous-angle ink distances."""
    result = np.full(len(bank), np.inf)
    for ref in (query, query.conj()):
        cross = np.einsum("nrk,rk->nk", bank, ref.conj())
        # irfft doubles all positive frequencies below Nyquist. We already
        # weighted those by sqrt(2) in both descriptors.
        spectrum_grid = cross.copy()
        spectrum_grid[:, 1:] *= 0.5
        score = np.fft.irfft(spectrum_grid, n=ANGLES) * ANGLES
        # At the global maximum the first derivative vanishes. Grid error
        # in twice the score is bounded by max|score''| times half-step².
        allowance = (np.pi / ANGLES) ** 2 * (abs(cross) @ (K * K))
        result = np.minimum(result, 2 * (1 - score.max(1)) - allowance)
    return np.sqrt(result.clip(min=0))


def observed_poses(neutral, records):
    """Apply each measured partial layout to the same neutral curve inventory."""
    assert len(records) == 48
    w = masses(neutral)
    for index, row in enumerate(records):
        if row is None:
            continue
        assert len(row) == len(neutral)
        valid = np.array([tr is not None for tr in row])
        if valid.sum() < 2 or w[valid].sum() < 0.5:
            continue
        dx, dy, turn, log_size = np.asarray([tr for tr in row if tr is not None]).T
        gain = np.exp(log_size / 100 + 1j * np.deg2rad(turn))
        origin = neutral[valid].mean(1, keepdims=True)
        model = (
            origin + (dx + 1j * dy)[:, None] + (neutral[valid] - origin) * gain[:, None]
        )
        yield index, model, valid, w[valid]


def evaluate(lines, training, observations):
    assert len(lines) == 5 and len(training) == 48
    neutral = lines[0]
    measured = list(observed_poses(neutral, observations))
    gallery = np.stack([spectrum(d) for d in training])

    # Negative controls test invariance on each fitted noun and a real replay.
    def transform(z):
        return (8.15 - 2.71j) - 1.73 * np.exp(0.8142j) * z.conj()

    rigid = transform(neutral)
    ink_copy = float(distances(spectrum(rigid), spectrum(neutral)[None])[0])
    pose_copy = pose_change(neutral, rigid)["pose"]
    replay = [transform(q[::-1]) for q in training[0][::-1]]
    replay_copy = float(distances(spectrum(replay), gallery)[0])
    controls = {
        "rigid_pose": pose_copy,
        "rigid_ink": ink_copy,
        "training_replay": replay_copy,
    }
    assert pose_copy < 1e-5 and max(ink_copy, replay_copy) < INK_CUTOFF

    rows = []
    for variant in lines:
        row = pose_change(neutral, variant)
        d = distances(spectrum(variant), gallery)
        idx = int(d.argmin())
        row.update(
            ink_min=float(d[idx]),
            nearest_train=idx,
            ink_pass=bool(d[idx] >= INK_CUTOFF),
        )
        matches = [
            (pose_change(other, variant[valid], w)["pose"], j)
            for j, other, valid, w in measured
        ]
        nearest, who = min(matches, default=(None, None))
        row.update(
            comparable=len(matches),
            observed_min=nearest,
            nearest_observed=who,
            observed_pass=None if nearest is None else nearest >= POSE_CUTOFF,
        )
        row["pass"] = row["pose_pass"] and row["ink_pass"]
        rows.append(row)
    assert not rows[0]["pass"] and rows[0]["pose"] < 1e-5
    return rows, controls


def summary(group):
    all_rows = [row for g in group for row in g[1:]]
    return {
        "nouns": len(group),
        "variants": len(all_rows),
        "neutral_ink_pass": sum(g[0]["ink_pass"] for g in group),
        "pose_pass": sum(q["pose_pass"] for q in all_rows),
        "ink_pass": sum(q["ink_pass"] for q in all_rows),
        "passed": sum(q["pass"] for q in all_rows),
        "two_or_more": sum(sum(q["pass"] for q in g[1:]) >= 2 for g in group),
        "observed_eligible": sum(q["observed_pass"] is not None for q in all_rows),
        "passed_and_observed": sum(
            q["pass"] and q["observed_pass"] is True for q in all_rows
        ),
        "pose_median": float(np.median([q["pose"] for q in all_rows])),
        "ink_min_median": float(np.median([q["ink_min"] for q in all_rows])),
    }


def main():
    start = time.monotonic()
    train, expanded, motion = [
        json.loads(p.read_bytes()) for p in (TRAIN, EXPANDED, MOTION)
    ]
    manifest = json.loads(Path("run/partfirst/sources.json").read_bytes())
    assert (
        set(train)
        == set(expanded)
        == set(motion)
        == set(manifest["dev"] + manifest["fresh"])
    )
    assert len(train) == 64
    rows, controls = {}, {}
    for word, sketches in train.items():
        drawings = [
            [np.array(x, float) + 1j * np.array(y, float) for x, y in d]
            for d in sketches
        ]
        lines = list(map(points, expanded[word]))
        rows[word], controls[word] = evaluate(lines, drawings, motion[word]["observed"])
    outputs = {"words": rows, "controls": controls, "all": summary(list(rows.values()))}
    for key in ("dev", "fresh"):
        outputs[key] = summary([rows[w] for w in manifest[key]])
    outputs["sha256"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (PROTOCOL, TRAIN, EXPANDED, MOTION, Path("posebank/novelty.py"))
    }
    outputs["seconds"] = round(time.monotonic() - start, 2)
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    RESULT.write_text(json.dumps(outputs, indent=1, allow_nan=False) + "\n")
    for key in ("all", "fresh", "dev", "seconds"):
        print(key, outputs[key])


if __name__ == "__main__":
    main()
