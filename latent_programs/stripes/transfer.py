"""Check prediction of unobserved stripe locations without matching image colors."""

import json

import numpy as np

from tabby.patterns import coverage

from .primitive import DEST, infer


# Independent construction in rotated coordinates. No renderer, RGB,
# outlines, or sample correspondences are passed to the estimator.
def _labels(xy, angle, pitch, phase, bend):
    w = np.deg2rad(angle)
    u, v = (xy @ [[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]] / pitch).T
    cycle = v + phase + bend * np.sin(u * np.pi / 2)
    return np.cos(2 * np.pi * cycle) > np.cos(0.38 * np.pi)


def probes():
    """Independent binary probes and a shaded raster, evaluated on a third shape."""
    rng = np.random.default_rng(201)
    # The source ellipse, source rectangle and test triangle have disjoint support.
    points = rng.uniform(-30, 30, (2200, 2))
    points = points[(points**2).sum(1) < 30**2] - [36, 0]
    raster = np.indices((52, 48)).reshape(2, -1).T - [24, 84]
    target = rng.uniform(6, 64, (5000, 2))
    target = target[target[:, 0] > target[:, 1]]
    results = []
    for i in range(8):
        angle = 7 + i * 22
        pitch = 6.0 + i * 1.25
        bend = (i % 5 - 2) * 0.05
        phase = rng.uniform(-0.5, 0.5)

        params = (angle, pitch, phase, bend)
        truth = _labels(target, *params)
        gray = (
            61
            + 0.7 * raster[:, 0]
            - 0.2 * raster[:, 1]
            + 94 * _labels(raster, *params)
            + rng.normal(0, 14, len(raster))
        )
        scores = {"base_only": float((~truth).mean())}
        for source, xy, data in [
            ("probes", points, _labels(points, *params)),
            ("gray", raster, gray),
        ]:
            p = {**infer(xy, data), "duty": 0.38}
            for label, offset in [(source, 0), (source + "_shift", 0.5)]:
                pred = (
                    coverage(({**p, "phase": p["phase"] + offset}, [0, 0]), target, 0)
                    > 0.5
                )
                scores[label] = float((pred == truth).mean())
        results.append(scores)
    return results


def missing_tiles():
    """Does a periodic term improve brightness prediction on withheld coat regions?"""
    from tabby.program import samples, visibility

    from .fit import OUT, SOURCE, reference
    from .primitive import base_scene

    scene, coat = base_scene(OUT)
    ref = reference(SOURCE)
    rows = {}
    for name, obj, ij, xy in samples(scene, visibility(scene)):
        if name not in coat:
            continue
        xy = xy - scene["groups"][obj["parent"]]["pivot"]
        brightness = ref[ij].mean(1)
        rows[name], _ = held_tiles(xy, brightness, 0.5)
    return rows


def held_tiles(xy, brightness, step):
    """All predictors receive identical visible samples and the same domain."""
    from scipy.spatial import cKDTree

    # Withhold whole 6 x 6 tiles using only rest coordinates, before
    # selecting frequency, angle, phase, bend or fitting illumination.
    col, row = np.floor(xy / 6).astype(int).T
    test = (col + 2 * row) % 4 == 0
    train = ~test
    if not test.any() or train.sum() < 12:
        raise ValueError("Insufficient held or observed points")
    p = {**infer(xy[train], brightness[train]), "duty": 0.38}
    stripe = coverage((p, [0, 0]), xy, step)
    flat = np.column_stack([np.ones(len(xy)), xy])
    design = np.column_stack([flat, stripe])
    shifted = coverage(({**p, "phase": p["phase"] + 0.5}, [0, 0]), xy, step)
    fit = np.linalg.lstsq(design[train], brightness[train], rcond=None)[0]
    plain = np.linalg.lstsq(flat[train], brightness[train], rcond=None)[0]

    # A dark band occupies duty of each cycle, not its complement.
    # A second fit tests the opposite polarity with the same angular frequency.
    dark = np.column_stack([flat, shifted])
    dark_fit = np.linalg.lstsq(dark[train], brightness[train], rcond=None)[0]
    bright_error = design[train] @ fit - brightness[train]
    dark_error = dark[train] @ dark_fit - brightness[train]
    use_dark = dark_error @ dark_error < bright_error @ bright_error
    predictions = {
        "plane": flat @ plain,
        "stripes": design @ fit,
        "half_shift": flat @ fit[:3] + shifted * fit[3],
        "either": dark @ dark_fit if use_dark else design @ fit,
    }
    # Same neighborhood used twice. Does removing stripes before local
    # interpolation and restoring them at the query improve prediction?
    distance, idx = cKDTree(xy[train]).query(xy[test], k=min(16, int(train.sum())))
    weights = 1 / distance
    weights /= weights.sum(axis=1, keepdims=True)
    local = (brightness[train][idx] * weights).sum(axis=1)
    delta = stripe[test] - (stripe[train][idx] * weights).sum(axis=1)
    actual = brightness[test]
    mae = {
        key: float(abs(pred[test] - actual).mean()) for key, pred in predictions.items()
    }
    mae["local"] = float(abs(local - actual).mean())
    mae["local_stripes"] = float(abs(local + delta * fit[3] - actual).mean())
    if use_dark:
        delta = shifted[test] - (shifted[train][idx] * weights).sum(axis=1)
        mae["local_either"] = float(abs(local + delta * dark_fit[3] - actual).mean())
        p["phase"] = round((p["phase"] + 0.5) % 1, 3)
    else:
        mae["local_either"] = mae["local_stripes"]
    return {"samples": int(test.sum()), **mae}, p


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    synthetic = probes()
    zebra = missing_tiles()
    report = {"synthetic_accuracy": synthetic, "coat_mae": zebra}
    (DEST / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    for series in (synthetic, list(zebra.values())):
        print(
            {
                key: round(float(np.mean([r[key] for r in series])), 4)
                for key in series[0]
            }
        )
    print(
        "Coat regions beating plain",
        sum(r["stripes"] < r["plane"] for r in zebra.values()),
        "of",
        len(zebra),
    )
