"""Join the external judgments to every generated scene and summarize paired changes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from clarity.draw import ROOT
from clarity.readout import score


def inventory(rows):
    return {
        "regions": len(rows),
        "near_edge": sum(r["clipped"] for r in rows),
        "multiple_polygons": sum(r["pieces"] > 1 for r in rows),
        "mean_overlap": float(np.mean([r["overlap"] for r in rows])),
        "median_area": float(np.median([r["area"] for r in rows])),
    }


def load():
    records = json.loads((ROOT / "manifest.json").read_text())
    scores = json.loads((ROOT / "readout.json").read_text())
    groups = defaultdict(dict)
    for row, verdict in zip(records, scores, strict=True):
        assert score(row, verdict["detections"]) == verdict
        k = row["variant"]
        idx = row["id"]
        assert k not in groups[idx]
        groups[idx][k] = {**row, **verdict}
    assert len(records) == 800 and sorted(groups) == list(range(320))
    for items in groups.values():
        g = items["original"]["group"]
        assert set(items) == (
            {"isolated", "original", "isolated_surface", "original_surface"}
            if g == "tinted"
            else {"original", "isolated"}
        )
        assert len({(r["text"], r["seed"]) for r in items.values()}) == 1
        assert (
            len({tuple(t["label"] for t in r["targets"]) for r in items.values()}) == 1
        )
    return groups


def results(rows):
    tints = [
        t["tint_error"]
        for r in rows
        for t in r["targets"]
        if t["tint_error"] is not None
    ]
    return {
        "scenes": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "targets": sum(len(r["targets"]) for r in rows),
        "hits": sum(sum(r["hits"]) for r in rows),
        "tint_mae": float(np.mean(tints)) if tints else None,
    }


def compare(groups, before, after):
    a = [g[before] for g in groups]
    b = [g[after] for g in groups]
    delta = np.array([int(y["exact"]) - int(x["exact"]) for x, y in zip(a, b)])
    rng = np.random.default_rng(873)
    boot = rng.choice(delta, size=(8000, len(delta))).mean(axis=1)
    return {
        before: results(a),
        after: results(b),
        "exact_delta": float(delta.mean()),
        "interval": np.percentile(boot, [2.5, 97.5]).tolist(),
        "wins": [r["id"] for r, d in zip(a, delta) if d > 0],
        "losses": [r["id"] for r, d in zip(a, delta) if d < 0],
    }


def main():
    records = load()
    audit = json.loads(Path("run/isolation.json").read_text())
    data = {k: inventory(audit[k]) for k in ["original", "isolated"]}
    data["common"] = len(
        {r["id"] for r in audit["original"]} & {r["id"] for r in audit["isolated"]}
    )
    print(data)
    groups = list(records.values())
    analyses = {"overall": compare(groups, "original", "isolated")}
    for group in ["single", "repeat", "mixed", "tinted"]:
        subset = [g for g in groups if g["original"]["group"] == group]
        assert len(subset) == 80
        analyses[group] = compare(subset, "original", "isolated")
    for k in ["original", "isolated"]:
        analyses[k + "_tint"] = compare(subset, k, k + "_surface")
    for key, values in analyses.items():
        print(
            key,
            {k: (len(v) if k in ("wins", "losses") else v) for k, v in values.items()},
        )
    Path("run/clarity.json").write_text(
        json.dumps({"inventory": data, "groups": analyses}, indent=2) + "\n"
    )
    with Path("run/clarity_scenes.jsonl").open("w") as f:
        for items in groups:
            f.writelines(
                json.dumps(r, separators=(",", ":")) + "\n" for r in items.values()
            )


if __name__ == "__main__":
    main()
