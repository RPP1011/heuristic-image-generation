"""Evaluation-only rigid correspondences. No future RGB or masks for forecasts."""

import json

import cv2
import numpy as np

from motion.source import scenes
from motion.thread_truth import probes

from .generate import decode
from .motion import HIDDEN, OUT, patch, trace
from .relations import dictionary


def types(im, pos):
    pixels = patch(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), pos)
    center = pixels - pixels.mean(1, keepdims=True)
    code = (center @ dictionary().T).argmax(1)
    return code, pixels.std(1)


def stamp(code, center):
    # Reuse the same decoder as text. No image or target-specific mask.
    return {
        "background": [15, 15, 15],
        "shared": {},
        "groups": [
            {
                "center": center,
                "size": 24,
                "nodes": [[10, 10, int(code), 25, 7, 7, 4, 4, 4]],
            }
        ],
    }


def energy():
    clean = decode({"background": [15] * 3, "shared": {}, "groups": []}).astype(float)
    stamps = np.stack(
        [abs(decode(stamp(k, [24, 24])) - clean).sum(2) for k in range(64)]
    )
    # A 4x4 motif spans 16 pixels. The expansion uses no nonlocal filters.
    mass = stamps[:, 84:108, 84:108].copy()
    assert np.allclose(mass.sum((1, 2)), stamps.sum((1, 2)))
    return mass / mass.sum((1, 2))[:, None, None]


def edit_score(pos, k, xy, labels, seg, mass):
    x, y = (np.rint(pos / 4) * 4).astype(int).T
    i, j = np.indices((24, 24)) - 12
    u = x[:, None, None] + j
    v = y[:, None, None] + i
    near = (u - xy[:, 0, None, None]) ** 2 + (v - xy[:, 1, None, None]) ** 2 <= 36
    ok = (
        (u >= 0)
        & (u < 128)
        & (v >= 0)
        & (v < 128)
        & (seg[v.clip(0, 127), u.clip(0, 127)] == labels[:, None, None])
    )
    return (mass[k] * near * ok).sum((1, 2))


def evaluate(scene, coef, mass):
    truth = probes(scene, 64)
    movie = scene["rgb"]
    pos = truth["clicks"]
    if not len(pos):
        return
    k, contrast = types(movie[3], pos)
    # Limit access structurally, even if trace later changes.
    inputs = {i: movie[i] for i in range(3, 23) if i not in HIDDEN}
    for t, methods in trace(inputs, pos, coef):
        valid = truth["visible"][:, t]
        xy = truth["xy"][:, t]
        visible = np.flatnonzero(valid)
        if not len(visible):
            continue
        # True point sampling below is a diagnostic of motif stability only.
        later, _ = types(movie[t], xy[valid])
        idx = np.roll(np.arange(len(pos)), 1)
        scores = {}
        for name, p in {
            **methods,
            "exchange": methods["local"][idx],
            "oracle": xy,
        }.items():
            delta = np.linalg.norm(p[valid] - xy[valid], axis=-1)
            scores["pck6_" + name] = delta <= 6
            scores["energy_" + name] = edit_score(
                p[valid],
                k[valid],
                xy[valid],
                truth["labels"][valid],
                scene["seg"][t],
                mass,
            )
        scores["survive"] = k[valid] == later
        scores["survive_wrong"] = k[idx[valid]] == later
        scores["strong"] = contrast[valid] > 9
        scores["returned"] = truth["blocked"][valid, 4:t].any(1)
        scores["moving"] = truth["dynamic"][valid]
        scores["frame"] = t * np.ones(len(visible))
        for j in range(len(visible)):
            yield {key: float(val[j]) for key, val in scores.items()}


def summarize(rows):
    clips = np.array([k for k, v in rows])
    d = {k: np.array([v[k] for _, v in rows]) for k in rows[0][1]}
    fields = [k for k in d if k.startswith(("survive", "pck", "energy"))]
    subsets = {
        "all": np.ones(len(rows), bool),
        "strong": d["strong"] > 0,
        "moving": d["moving"] > 0,
        "returned": d["returned"] > 0,
    }
    report = {}
    for name, sel in subsets.items():
        if not sel.any():
            continue
        ids, inv = np.unique(clips[sel], return_inverse=True)
        n = np.bincount(inv)
        means = {k: np.bincount(inv, v[sel]) / n for k, v in d.items() if k in fields}
        metrics = {k: float(v.mean()) for k, v in means.items()}
        rng = np.random.default_rng(53)
        repeat = rng.integers(len(ids), size=(4000, len(ids)))
        pairs = [("survive", "survive_wrong")]
        pairs.extend(
            [
                (q + "local", q + b)
                for b in ("fixed", "chain", "velocity", "exchange")
                for q in ("energy_", "pck6_")
            ]
        )
        intervals = {}
        for a, b in pairs:
            diff = means[a] - means[b]
            intervals[a + "_minus_" + b] = [
                float(diff.mean()),
                *np.quantile(diff[repeat].mean(1), [0.025, 0.975]).tolist(),
            ]
        report[name] = {
            "clips": len(ids),
            "observations": int(n.sum()),
            "macro": metrics,
            "difference": intervals,
        }
    return report


def main():
    cv2.setNumThreads(1)
    coef = np.array(json.loads((OUT / "trained.json").read_text())["motion"])
    mass = energy()
    rows = []
    ids = []
    for i in (24, 25):
        for s in scenes("test", i, diagnostic=True):
            ids.append(str(s["id"]))
            rows.extend((ids[-1], v) for v in evaluate(s, coef, mass))
    assert len(ids) == len(set(ids))
    meta = json.loads((OUT / "tracks.json").read_text())
    assert not {"movi/" + i for i in ids} & set(meta["tracks"])
    report = dict(ids=ids, **summarize(rows))
    (OUT / "temporal.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(ids), len(rows), report["all"]["macro"])


if __name__ == "__main__":
    main()
