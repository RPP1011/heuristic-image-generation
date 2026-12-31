"""Check for corroborated foreground layers on the quantized edit ray."""

import numpy as np

from .blockers import _project, _unit


def _layers(gaps, weights, source):
    """Accumulate votes for depth layers spaced by one percent of the radius."""
    # Linear assignment to adjacent bins, then a narrow depth tolerance.
    x = gaps * 100
    start = int(np.floor(x.min(initial=0))) - 2
    bins = np.arange(start, int(np.ceil(x.max(initial=0))) + 3)
    i = np.floor(x).astype(int)
    f = x - i
    n = len(bins) * 8
    key = (i - start) * 8 + source
    table = (
        np.bincount(key, weights * (1 - f), minlength=n)
        + np.bincount(key + 8, weights * f, minlength=n)
    ).reshape(-1, 8)
    kernel = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
    padded = np.pad(table, ((3, 3), (0, 0)))
    smooth = sum(w * padded[j : j + len(table)] for j, w in enumerate(kernel))
    return bins / 100, smooth


def predict(cloud, origin, radius, cams, target, path):
    """Return obstruction in [0,1] and evidence, using no query image."""
    if len(cams) != 8:
        raise ValueError("Expected eight source cameras")
    info = _project(cloud, origin, radius, target, path)
    if info is None:
        return 1.0, {"reason": "outside"}
    xyz, ids, uv, click, gaps = info
    d2 = ((uv - click) ** 2).sum(1)
    near = (d2 <= 6**2) & (gaps > -0.08)
    ids = ids[near]
    trace = {"pixel": click.tolist(), "samples": len(ids)}
    if not len(ids):
        return 0.0, {**trace, "reason": "empty ray"}
    source = cloud[ids, 5] >> 5
    quality = (cloud[ids, 5] & 31) / 31
    centers = np.stack([cam.center for cam in cams])
    rays = _unit(xyz[ids] - centers[source])
    sight = _unit(xyz[ids] - target.center)
    cosine = (rays * sight).sum(1).clip(-1, 1)
    # A single source cannot veto an edit. Saturate each camera separately
    # before multiplying votes from different cameras at the same depth.
    w = (0.06 + quality**2) * np.exp(-d2[near] / 8 - 2 * (1 - cosine))
    z, support = _layers(gaps[near].astype(float), w, source)
    vote = support / (support + 0.32)
    pair = (vote.sum(1) ** 2 - (vote**2).sum(1)).clip(min=0) / 2
    pair[(support > 0).sum(1) < 2] = 0
    # Smooth the split between the center and a foreground depth layer.
    ahead = 1 / (1 + np.exp(np.clip((0.022 - z) / 0.008, -60, 60)))
    block = pair * ahead
    winner = int(block.argmax())
    peak = block[winner]
    clear = float((pair * (1 - ahead)).max())
    score = peak / (peak + clear + 0.12)
    trace.update(
        gap=float(z[winner]),
        foreground=float(peak),
        clear=clear,
        camera_votes=vote[winner].tolist(),
    )
    return float(score), trace


def compare(subjects, visible, scores, recall=0.93):
    """Describe the operating point on this dataset, without fitting a cutoff.

    A shared score threshold retains at least the requested mean visible recall.
    Give each subject equal weight within each class and keep all boundary ties.
    """
    subjects, visible, scores = map(np.asarray, (subjects, visible, scores))
    positives = []
    negatives = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        good = scores[mask & visible]
        bad = scores[mask & ~visible]
        if not len(good) or not len(bad):
            raise ValueError("Both outcomes needed for each subject")
        positives.append(good)
        negatives.append(bad)
    values = np.concatenate(positives)
    weights = np.concatenate(
        [np.full(len(g), 1 / (len(g) * len(positives))) for g in positives]
    )
    order = np.argsort(values)
    threshold = values[order[np.searchsorted(weights[order].cumsum(), recall)]]
    auc = []
    for good, bad in zip(positives, negatives, strict=True):
        delta = bad[:, None] - good
        auc.append(float((delta > 0).mean() + 0.5 * (delta == 0).mean()))
    return {
        "cutoff": float(threshold),
        "auc": float(np.mean(auc)),
        "recall": float(np.mean([(good <= threshold).mean() for good in positives])),
        "reject": float(np.mean([(bad > threshold).mean() for bad in negatives])),
        "per_subject_auc": auc,
    }


def evaluate():
    """Replay the existing eight return scenes only. Labels enter scoring only."""
    import json

    from . import return_replay as rr
    from . import view3d as v

    scenes = json.loads(rr.OUT.read_text())["scenes"]
    if len(scenes) != 8:
        raise ValueError("Expected eight return development scenes")
    data = []
    for i, scene in enumerate(scenes):
        model, o, r, cameras = rr.load(i, scene, split="return", cache=rr.CACHE)
        cams = [cameras[j] for j in v.SOURCE]
        for row in scene["rows"]:
            path = scene["records"][row["query"]]["path"]
            score, _ = predict(model.base, o, r, cams, cameras[row["view"]], path)
            # return_eval stores twice the old visibility minus one.
            data.append((i, row["visible"], (1 - row["scores"]["depth"]) / 2, score))
    subjects, visible, old, new = zip(*data, strict=True)
    return {
        "blockers": compare(subjects, visible, old),
        "veto": compare(subjects, visible, new),
    }


if __name__ == "__main__":
    print(evaluate())
