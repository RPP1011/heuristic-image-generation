"""A small, inspectable vocabulary of pose-relative object placement rules."""

import numpy as np


def features(pose, aspect):
    """Landmarks in actor-long-side units around box center, independent of target."""
    points = np.asarray(pose, float)
    xy = (points[:, :2] - 0.5) * np.array([min(aspect, 1), min(1 / aspect, 1)])
    known = points[:, 2] > 0
    results = {}
    for name, indices in (
        ("face", range(5)),
        ("shoulders", (5, 6)),
        ("elbows", (7, 8)),
        ("wrists", (9, 10)),
        ("hips", (11, 12)),
        ("knees", (13, 14)),
        ("ankles", (15, 16)),
    ):
        valid = [i for i in indices if known[i]]
        if not valid:
            continue
        pair = xy[valid]
        results[name] = pair.mean(0)
        if len(indices) == 2:
            results["higher " + name] = pair[pair[:, 1].argmin()]
            results["lower " + name] = pair[pair[:, 1].argmax()]
            results["outer " + name] = pair[np.sum(pair**2, axis=1).argmax()]
    return results


def learn(rows):
    """Choose one articulated anchor, discrete gain and robust offset per group."""
    target = np.array([r["center"] for r in rows])
    median = np.median(target, axis=0)
    scale = float(np.median([r["scale"] for r in rows]))
    best = {
        "n": len(rows),
        "center": median.tolist(),
        "scale": scale,
        "anchor": "box",
        "gain": 0,
        "offset": median.tolist(),
    }
    base = np.linalg.norm(target - median, axis=1)
    # A body rule must earn its complexity on enough training photos.
    optimum = base.mean() - 0.005 - 0.25 / len(rows)
    for name in sorted(set().union(*(r["features"] for r in rows))):
        use = np.array([name in r["features"] for r in rows])
        if use.sum() < 12:
            continue
        anchors = np.array([r["features"][name] for r in rows if name in r["features"]])
        for gain in (0.5, 1.0, 1.5):
            residual = target[use] - gain * anchors
            offset = np.median(residual, axis=0)
            loss = (
                np.linalg.norm(residual - offset, axis=1).sum() + base[~use].sum()
            ) / len(rows)
            if loss < optimum:
                optimum = loss
                best.update(anchor=name, gain=gain, offset=offset.tolist())
    return best


def locate(rule, landmarks):
    if rule["anchor"] not in landmarks:
        return np.array(rule["center"])
    return np.array(rule["offset"]) + rule["gain"] * np.asarray(
        landmarks[rule["anchor"]]
    )
