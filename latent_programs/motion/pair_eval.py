"""Simulate manual correspondence using evaluation-only visibility and points."""

import json
from pathlib import Path

import numpy as np

from . import locked, probes
from . import view3d as v
from .anchor_eval import OUT, TINT, compare, location, result, summarize
from .anchor_replay import load
from .pair_click import triangulate


def paired(cams, points, origin, r, trace):
    uv = cams[0].project(points)[0]
    idx = np.linalg.norm(uv - trace["click"], axis=1).argmin()
    np.testing.assert_allclose(uv[idx], trace["click"], atol=1e-4)

    def ray(cam, pixel):
        direction = cam.rays(pixel)
        return direction / np.linalg.norm(direction)

    first = np.rint(uv[idx]).clip(0, 127)
    direction = ray(cams[0], first)
    possible = []
    for j in v.SOURCE[1:]:
        proj, vis = probes.projection(points, cams[j], r)
        if vis[idx]:
            xy = np.rint(proj[idx]).clip(0, 127)
            sine = float(np.linalg.norm(np.cross(direction, ray(cams[j], xy))))
            possible.append((sine, j, xy))
    baseline = trace["paths"]["front"]
    record = {"first": first.tolist(), "paths": {}, "reject": []}
    if possible:
        _, j, second = max(possible, key=lambda item: item[0])
        record.update(second=second.tolist(), view=j)
    for key, offset in [
        ("paired", 0),
        ("left", -2),
        ("right", 2),
        ("up", -2j),
        ("down", 2j),
    ]:
        path = baseline
        if possible:
            pixel = second + np.array([offset.real, offset.imag])
            try:
                path, detail = triangulate(cams[0], cams[j], first, pixel, origin, r)
                if key == "paired":
                    record.update(detail)
            except ValueError:
                record["reject"].append(key)
        record["paths"][key] = path
    return record


def main():
    reports = json.loads(OUT.read_text())["scenes"]
    scenes = []
    for i, rec in enumerate(reports):
        scene, o, r, cams = load(i, rec)
        src = [cams[j] for j in v.SOURCE]
        points = probes.read(rec["id"])
        clicks = [paired(cams, points, o, r, q) for q in rec["traces"]]
        rows = []
        for j in v.TARGET:
            questions = [row for row in rec["rows"] if row["view"] == j]
            paths = list(
                dict.fromkeys(
                    path
                    for row in questions
                    for path in clicks[row["query"]]["paths"].values()
                )
            )
            ids = [scene.select(path) for path in paths]
            base, edits = locked.draw(scene.base, o, r, src, cams[j], ids, TINT)
            edits = dict(zip(paths, edits, strict=True))
            for row in questions:
                k = row["query"]
                scores = {}
                for name, path in clicks[k]["paths"].items():
                    uv = cams[j].project(location(path, scene.base, o, r))[0]
                    scores[name] = result(
                        base, edits[path], uv, np.array(row["target"])
                    )
                single = scores.pop("paired")
                perturbed = {
                    key: float(np.mean([m[key] for m in scores.values()]))
                    for key in single
                }
                rows.append(
                    {
                        "query": k,
                        "view": j,
                        "scores": {
                            "front": row["scores"]["front"],
                            "paired": single,
                            "perturbed": perturbed,
                        },
                    }
                )
        metrics = summarize([row["scores"] for row in rows])
        scenes.append(
            {"id": rec["id"], "metrics": metrics, "rows": rows, "clicks": clicks}
        )
        print(
            rec["class"],
            sum("gap" in q for q in clicks),
            [round(m["error"], 2) for m in metrics.values()],
            flush=True,
        )
    summary = summarize([s["metrics"] for s in scenes])
    interval = {
        a: {k: compare(scenes, a, "front", k) for k in summary[a]}
        for a in ("paired", "perturbed")
    }
    print(summary, interval)
    Path("run/motion_pair.json").write_text(
        json.dumps(
            {"summary": summary, "comparison": interval, "scenes": scenes},
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
