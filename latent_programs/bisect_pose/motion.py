"""Recover one selection from two RGB frames and apply it in a new direction."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from zipfile import ZipFile

import cv2
import numpy as np

from affinity.edits import png
from affinity.generate import translate
from discovery.geometry import decode, matrix
from discovery.hidden import interval
from discovery.review import SET

from .inverse import STEP, align, anchor, movement, record
from .probe import footprints
from .scene import PRIMARY, ROOT, planted

TEST = (-8, 12)
METHODS = ["static", "all", "opposite", "motion", "oracle"]
WORDS = list(SET["words"]) + list(SET["lessons"])


def detect(positions, transform, before, after, delta, k):
    """Each patch votes to keep its position or follow the supplied displacement."""
    offsets = np.indices((4, 4))[::-1].reshape(2, -1).T - 1.5
    local = np.array(positions)[:, None, :] + offsets

    def sample(img, step):
        xy = (local + step) @ transform[:2, :2].T + transform[:2, 2] - 0.5
        good = ((xy >= 0) & (xy <= len(img) - 1)).all(-1)
        return cv2.remap(
            img.astype("f"),
            xy.astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ), good

    first, ok = sample(before, (0, 0))
    static, _ = sample(after, (0, 0))
    following, seen = sample(after, delta)
    error = abs(first - static).mean(2) - abs(first - following).mean(2)
    # Prefer a coherent neighborhood where individual cells contain little texture.
    confidence = (error * ok * seen).mean(1)
    points = np.array(positions)
    row, col = ((points - points.min(0)) // 4).T
    grid = np.zeros((row.max() + 1, col.max() + 1), "f")
    grid[row, col] = confidence
    smooth = cv2.GaussianBlur(grid, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
    moved = (confidence + smooth[row, col]) > 0
    moved[k] = True
    return moved


def predict(word):
    cv2.setNumThreads(1)
    z = planted(word)
    k = anchor(z["groups"][1])
    before = decode(z)
    observed = decode(translate(z, 1, k, *STEP))
    # No region or part data supplied to detect().
    g = align(z, word, "decoded")["groups"][1]
    ids = np.array(g["regions"])
    xy = [[p["x"], p["y"]] for p in g["parts"]]
    choices = [ids == ids[k], np.ones(len(ids), bool)]
    for step in [tuple(-v for v in STEP), STEP]:
        choices.append(detect(xy, matrix(g), before, observed, step, k))
    return word, {
        "anchor": k,
        "n": len(ids),
        "choices": [np.flatnonzero(a).tolist() for a in choices],
    }


def estimate(estimate_z, selection):
    z = deepcopy(estimate_z)
    g = z["groups"][1]
    mark = max(g["regions"]) + 1
    for i in selection:
        g["regions"][i] = mark
    return z


def score(pair, *, save=True):
    cv2.setNumThreads(1)
    word, row = pair
    z = planted(word)
    k = row["anchor"]
    recovered = align(z, word, "decoded")
    before = decode(recovered).astype("i2")
    reference = translate(z, 1, k, *TEST)
    target = decode(reference)
    effect = target.astype("i2") - decode(z)
    area = footprints(z)[0] | footprints(reference)[0]
    oracle = deepcopy(recovered)
    oracle["groups"][1]["regions"] = z["groups"][1]["regions"].copy()
    candidates = [estimate(recovered, ids) for ids in row["choices"]] + [oracle]
    rows = {}
    images = {"target": png(target), "before": png(before.astype("u1"))}
    for name, u in zip(METHODS, candidates, strict=True):
        assert len(u["groups"][1]["parts"]) == row["n"]
        changed = translate(u, 1, k, *TEST)
        image = decode(changed)
        images[name] = png(image)
        diff = (image - before) - effect
        rows[name] = {
            **movement(z, u, k),
            "effect_mae": float(np.abs(diff)[area].mean()),
        }
        if save and word == PRIMARY and name in ["static", "motion", "oracle"]:
            record("test-" + name, changed)
    if save and word == PRIMARY:
        record("test-target", reference)
    return word, rows, images


def summary(rows):
    out = {}
    for group, words in [
        ("all", WORDS),
        ("original", SET["words"]),
        ("lessons", SET["lessons"]),
    ]:
        a = np.array(
            [
                [
                    [rows[w][m][f] for f in ["selection_iou", "effect_mae"]]
                    for m in METHODS
                ]
                for w in words
            ]
        )
        changes = np.array(interval(a[:, [3]] - a[:, :3]))
        out[group] = {
            "n": len(a),
            "methods": METHODS,
            "columns": ["selection_iou", "effect_mae"],
            "means": interval(a),
            "motion_minus_controls": changes.tolist(),
            "passes": bool(
                (changes[:, 0, 1] > 0).all() and (changes[:, 1, 2] < 0).all()
            ),
        }
    return out


def run(forecast):
    path = ROOT / "predictions.json"
    with ProcessPoolExecutor(2) as pool:
        if forecast:
            rows = {}
            for i, (w, row) in enumerate(pool.map(predict, WORDS)):
                rows[w] = row
                if i % 10 == 9:
                    print(i + 1, flush=True)
            path.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
            return
        rows = {}
        with ZipFile(ROOT / "motion.zip", "w") as f:
            for i, (w, stats, images) in enumerate(
                pool.map(score, json.loads(path.read_bytes()).items())
            ):
                rows[w] = stats
                for key, im in images.items():
                    f.writestr(w + "/" + key + ".png", im)
                if i % 10 == 9:
                    print(i + 1, flush=True)
    result = summary(rows)
    (ROOT / "motion.json").write_text(
        json.dumps({"rows": rows, "summary": result}, indent=1) + "\n"
    )
    for k, v in result.items():
        print(k, np.round(np.array(v["means"])[..., 0], 3), v["passes"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    run(not parser.parse_args().score)
