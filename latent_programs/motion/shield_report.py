"""Aggregate by scene. Interpolate each ROC at fixed visible recall."""

import json

import numpy as np

from . import shield
from . import view3d as v
from .return_eval import episodes
from .shield_eval import CACHE, OUT, jobs

EDIT_RULES = {
    "always": ("base", None),
    "combined": ("base", "combined"),
    "veto": ("base", "veto"),
    "radius": ("base", "radius"),
    "partial": ("partial", "combined"),
    "partial_always": ("partial", None),
    "partial_veto": ("partial", "veto"),
}
COUNTS = ("visible", "hidden", "nearer", "moving", "episodes", "success")


def rank(visible, scores, recall=0.93):
    """Mean probability of rejecting a hidden point with ties randomized."""
    good = scores[visible]
    bad = scores[~visible]
    if not len(good) or not len(bad):
        return {}
    delta = good[:, None] - bad
    threshold = np.sort(good)[::-1][int(np.ceil(recall * len(good))) - 1]
    accept = (recall * len(good) - (good > threshold).sum()) / (good == threshold).sum()
    return {
        "auc": float((delta > 0).mean() + 0.5 * (delta == 0).mean()),
        "reject93": float(
            (bad < threshold).mean() + (1 - accept) * (bad == threshold).mean()
        ),
    }


def score(scene):
    images = {
        m: {
            k: float(np.mean([a["metrics"][m][k] for a in scene["views"]]))
            for k in ("mae", "center_mae", "ssim", "psnr")
        }
        for m in shield.METHODS
    }
    rows = scene["rows"]
    y = np.array([a["visible"] for a in rows], bool)
    pairs = episodes(rows)
    extra = {}
    if scene["domain"] == "movi":
        for label, col in (("nearer", "nearer_mask"), ("moving", "dynamic_mask")):
            mask = scene["detail"][col]
            extra[label] = np.array(
                [mask[v.TARGET.index(a["view"])][a["query"]] for a in rows], bool
            )
    counts = {
        "visible": int(y.sum()),
        "hidden": int((~y).sum()),
        "episodes": len(pairs),
        **{k: int(m.sum()) for k, m in extra.items()},
    }
    edits = {}
    for key, (m, gate) in EDIT_RULES.items():
        if gate is None:
            show = np.ones(len(y), bool)
            d = {}
        else:
            scores = np.array([a["scores"][gate] for a in rows])
            show = scores >= shield.CUTS[gate]
            d = rank(y, scores)
        local = np.array([a[m]["local"] for a in rows]) * show
        peak = np.array([a[m]["peak"] for a in rows]) * show
        if y.any():
            d.update(
                recall=float(show[y].mean()),
                hit=float((local[y] >= 8).mean()),
                strong=float((local[y] >= 32).mean()),
            )
        if (~y).any():
            d.update(
                reject=float((~show[~y]).mean()),
                quiet=float((peak[~y] < 8).mean()),
                leak=float((peak[~y] >= 32).mean()),
            )
        if y.any() and (~y).any():
            d["balanced"] = (d["quiet"] + d["hit"]) / 2
        successes = sum(bool(peak[u] < 8 and local[w] >= 8) for u, w in pairs)
        if pairs:
            d["return"] = successes / len(pairs)
        counts[key] = {
            "success": successes,
            "hit": int((local[y] >= 8).sum()),
            "quiet": int((peak[~y] < 8).sum()),
        }
        for k, mask in extra.items():
            counts[key][k] = int((peak[mask] < 8).sum())
            if mask.any():
                d[k] = float((peak[mask] < 8).mean())
        edits[key] = d
    return {"image": images, "edit": edits, "counts": counts}


def paired(values):
    x = np.asarray(values)
    draws = np.random.default_rng(412).choice(x, (10000, len(x))).mean(1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "positive": int((x > 0).sum()),
        "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def aggregate(scenes):
    reports = [a["report"] for a in scenes]
    counts = {"scenes": len(scenes), "clicks": sum(len(a["commands"]) for a in scenes)}
    for key in COUNTS[:-1]:
        if key in reports[0]["counts"]:
            counts[key] = sum(a["counts"][key] for a in reports)
    for m in EDIT_RULES:
        counts[m] = {
            k: sum(a["counts"][m][k] for a in reports) for k in reports[0]["counts"][m]
        }
    results = {"counts": counts}
    for task, methods in (("image", shield.METHODS), ("edit", EDIT_RULES)):
        averages = {}
        sizes = {}
        for m in methods:
            cases = [a[task][m] for a in reports]
            keys = sorted(set().union(*cases))
            averages[m] = {
                k: float(np.mean([a[k] for a in cases if k in a])) for k in keys
            }
            sizes[m] = {k: sum(k in a for a in cases) for k in keys}
        diffs = {}
        tests = (
            (("partial", m) for m in methods if m != "partial")
            if task == "image"
            else ((m, "combined") for m in methods if m != "combined")
        )
        for a, b in tests:
            diffs[f"{a}-{b}"] = {
                k: paired(
                    [
                        s[task][a][k] - s[task][b][k]
                        for s in reports
                        if k in s[task][a] and k in s[task][b]
                    ]
                )
                for k in averages[a]
                if k in averages[b]
            }
        results[task] = {"mean": averages, "sizes": sizes, "differences": diffs}
    return results


def main():
    scenes = []
    for group, i in jobs():
        key = f"{group}_{i:02d}"
        record = json.loads((CACHE / (key + ".json")).read_text())
        assert record["key"] == key
        record["report"] = score(record)
        scenes.append(record)
    assert len({a["id"] for a in scenes}) == len(scenes) == 55
    summaries = {
        domain: aggregate([s for s in scenes if s["domain"] == domain])
        for domain in ("photo", "movi")
    }
    OUT.write_text(
        '{"summary":'
        + json.dumps(summaries, indent=1, allow_nan=False)
        + ', "scenes":[\n'
        + ",\n".join(
            json.dumps(s, separators=(",", ":"), allow_nan=False) for s in scenes
        )
        + "]}\n"
    )
    for domain, item in summaries.items():
        print(domain, item["counts"])
        print(item["image"]["mean"])


if __name__ == "__main__":
    main()
