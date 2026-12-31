"""Equal-scene comparisons of visibility decisions and actual RGB changes."""

import json

import numpy as np

from .clearance import CUT
from .clearance_eval import CACHE, INTERVAL, OUT
from .return_eval import episodes
from .shield_report import paired, rank
from .view3d import TARGET

RULES = {
    "original": ("old", "previous", CUT["previous"]),
    "original_combined": ("old", "combined", CUT["combined"]),
    "always": ("new", None, 0),
    "rethreshold": ("new", "previous", 0.14),
    **{k: ("new", k, v) for k, v in CUT.items()},
}


def score(scene):
    rows = scene["rows"]
    y = np.array([a["visible"] for a in rows], bool)
    pairs = episodes(rows)
    counts = {
        "visible": int(y.sum()),
        "hidden": int((~y).sum()),
        "episodes": len(pairs),
    }
    result = {}
    for name, (model, rule, cut) in RULES.items():
        col = "original_scores" if model == "old" else "scores"
        x = np.array([a[col][rule] if rule else 1.0 for a in rows])
        show = x >= cut
        hit = show & np.array([a[model]["local"] >= 8 for a in rows], bool)
        quiet = ~show | np.array([a[model]["peak"] < 8 for a in rows], bool)
        data = rank(y, x)
        if y.any():
            data.update(hit=float(hit[y].mean()), recall=float(show[y].mean()))
        if (~y).any():
            data.update(quiet=float(quiet[~y].mean()), reject=float((~show[~y]).mean()))
        if y.any() and (~y).any():
            data["balanced"] = (data["quiet"] + data["hit"]) / 2
        successes = sum(bool(quiet[a] and hit[b]) for a, b in pairs)
        gated = sum(bool(not show[a] and show[b]) for a, b in pairs)
        if pairs:
            data.update(success=successes / len(pairs), gate=gated / len(pairs))
        counts[name] = {"success": successes, "gate": gated}
        if scene["domain"] == "movi":
            for label, field in (("nearer", "nearer_mask"), ("moving", "dynamic_mask")):
                flags = scene["detail"][field]
                mask = np.array(
                    [flags[TARGET.index(row["view"])][row["query"]] for row in rows],
                    bool,
                )
                counts[label] = int(mask.sum())
                counts[name][label] = int(quiet[mask].sum())
        result[name] = data
    images = {
        m: {
            k: float(np.mean([a[m][k] for a in scene["views"]]))
            for k in ("mae", "ssim")
        }
        for m in ("base", "tracked")
    }
    return {"images": images, "counts": counts, "rules": result, "pairs": pairs}


def aggregate(records):
    reports = [r["report"] for r in records]
    counts = {
        "scenes": len(records),
        "clicks": sum(len(r["commands"]) for r in records),
    }
    for k, v in reports[0]["counts"].items():
        if isinstance(v, int):
            counts[k] = sum(r["counts"][k] for r in reports)
        else:
            counts[k] = {j: sum(r["counts"][k][j] for r in reports) for j in v}
    images = {}
    for metric in ("mae", "ssim"):
        a, b = [
            np.array([r["images"][name][metric] for r in reports])
            for name in ("base", "tracked")
        ]
        images[metric] = {
            "base": float(a.mean()),
            "tracked": float(b.mean()),
            "change": paired(b - a),
        }
    rules = [r["rules"] for r in reports]
    metrics = sorted(set.union(*(set(r["combined"]) for r in rules)))
    means = {}
    for name in RULES:
        means[name] = {
            m: float(np.mean([r[name][m] for r in rules if m in r[name]]))
            for m in metrics
        }
    tests = [("combined", m) for m in RULES if m != "combined"]
    tests.extend(
        [
            ("previous", "original"),
            ("original_combined", "original"),
            ("relative", "previous"),
        ]
    )
    comparisons = {
        f"{a}-{b}": {
            m: paired([r[a][m] - r[b][m] for r in rules if m in r[a]]) for m in metrics
        }
        for a, b in tests
    }
    return {
        "counts": counts,
        "images": images,
        "means": means,
        "differences": comparisons,
    }


if __name__ == "__main__":
    keys = [r["key"] for r in json.loads(INTERVAL.read_text())["scenes"]]
    keys.extend([f"movi_{i:02d}" for i in range(15)])
    scenes = [json.loads((CACHE / (key + ".json")).read_text()) for key in keys]
    assert [s["key"] for s in scenes] == keys and len({s["id"] for s in scenes}) == 51
    for s in scenes:
        s["report"] = score(s)
    groups = {
        "photos": scenes[:36],
        "first24": scenes[:24],
        "orbit": scenes[24:36],
        "movi": scenes[36:],
    }
    summary = {name: aggregate(rows) for name, rows in groups.items()}
    OUT.write_text(
        json.dumps(
            {"rules": RULES, "summary": summary, "scenes": scenes},
            allow_nan=False,
            indent=1,
        )
        + "\n"
    )
    for name, s in summary.items():
        print(name, s["counts"], s["images"])
        for m, d in s["means"].items():
            print(m, " ".join(f"{k} {v:.4f}" for k, v in d.items()))
        for m, d in s["differences"].items():
            print(
                m,
                " ".join(
                    f"{k} {v['mean']:.4f} [{v['ci'][0]:.4f},{v['ci'][1]:.4f}]"
                    for k, v in d.items()
                ),
            )
