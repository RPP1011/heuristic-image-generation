"""Post hoc diagnostic of viewpoint weighting, with probe positions for evaluation only."""

import json
from pathlib import Path

import numpy as np

from . import anchor, locked, probes
from . import view3d as v
from .anchor_eval import TINT, location, result, summarize
from .anchor_replay import load
from .orbit_eval import CACHE, OUT


def inspect(i, scene, reference):
    model, o, r, cams = load(i, scene, split="orbit", cache=CACHE)
    src = [cams[j] for j in v.SOURCE]
    pts = probes.read(scene["id"])
    uv = cams[0].project(pts)[0]
    ids = [np.linalg.norm(uv - t["click"], axis=1).argmin() for t in scene["traces"]]
    methods = ["probe", "pooled"]
    paths = {
        "probe": [anchor.center(pts[k], o, r) for k in ids],
        "pooled": [t["paths"]["pooled"] for t in scene["traces"]],
    }
    rows = []
    for j in v.TARGET:
        target = cams[j]
        xy, vis = probes.projection(pts, target, r)
        _, z = target.project(pts)
        selected = [
            k
            for k, id_ in enumerate(ids)
            if z[id_] > 0 and ((xy[id_] >= 1) & (xy[id_] < 127)).all()
        ]
        if not selected:
            continue
        paths_here = list(dict.fromkeys(paths[m][k] for m in methods for k in selected))
        indices = [model.select(p) for p in paths_here]
        predictions = {}
        for name, inputs in [("normal", src), ("neutral", [target] * 8)]:
            # Substituting the query center makes the ray and camera distances zero.
            base, edits = locked.draw(model.base, o, r, inputs, target, indices, TINT)
            predictions[name] = base, dict(zip(paths_here, edits, strict=True))
        for k in selected:
            id_ = ids[k]
            seen = bool(vis[id_])
            scores = {}
            for method in methods:
                path = paths[method][k]
                xyz = location(path, model.base, o, r)
                pred = target.project(xyz)[0]
                for name, (base, edits) in predictions.items():
                    score = result(base, edits[path], pred, xy[id_])
                    score["strong"] = int(score["peak"] >= 32)
                    scores[method + "_" + name] = score
                    if name == "normal" and seen:
                        expected = next(
                            row
                            for row in reference["rows"]
                            if row["query"] == k and row["view"] == j
                        )
                        np.testing.assert_allclose(
                            score["error"], expected[method]["error"]
                        )
            rows.append({"view": j, "query": k, "visible": seen, "scores": scores})
    return {"id": scene["id"], "rows": rows}


def main():
    scenes = json.loads(OUT.read_text())["scenes"]
    reference = json.loads(OUT.with_name("motion_orbit_probe.json").read_text())[
        "results"
    ]
    audit = []
    for i, (s, ref) in enumerate(zip(scenes, reference, strict=True)):
        audit.append(inspect(i, s, ref))
        print(s["class"], flush=True)
    summary = {}
    for key, visible in [("visible", True), ("hidden", False)]:
        per_scene = []
        pairs = 0
        for s in audit:
            rows = [r["scores"] for r in s["rows"] if r["visible"] == visible]
            if rows:
                per_scene.append(summarize(rows))
                pairs += len(rows)
        summary[key] = {
            "count": pairs,
            "subjects": len(per_scene),
            "metrics": summarize(per_scene),
        }
        print(key, summary[key])
    Path("run/motion_orbit_visibility.json").write_text(
        json.dumps({"summary": summary, "scenes": audit}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
