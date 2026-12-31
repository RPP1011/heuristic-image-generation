"""Evaluation only. Give the editor the exact point that generated each click."""

import json
from pathlib import Path

import numpy as np

from . import anchor, locked, probes
from . import view3d as v
from .anchor_eval import OUT, TINT, compare, location, result, summarize
from .anchor_replay import load


def main():
    reports = json.loads(OUT.read_text())["scenes"]
    audit = []
    for i, rec in enumerate(reports):
        scene, origin, r, cams = load(i, rec)
        src = [cams[j] for j in v.SOURCE]
        points = probes.read(rec["id"])
        uv, _ = cams[0].project(points)
        paths = []
        for k, trace in enumerate(rec["traces"]):
            idx = np.linalg.norm(uv - trace["click"], axis=1).argmin()
            pt = points[idx]
            np.testing.assert_allclose(uv[idx], trace["click"], atol=1e-4)
            for row in rec["rows"]:
                if row["query"] == k:
                    np.testing.assert_allclose(
                        cams[row["view"]].project(pt)[0], row["target"], atol=1e-3
                    )
            address = anchor.center(pt, origin, r)
            xyz = location(address, scene.base, origin, r)
            paths.append((address, xyz))
        rows = []
        for j in v.TARGET:
            questions = [row for row in rec["rows"] if row["view"] == j]
            ids = [scene.select(paths[q["query"]][0]) for q in questions]
            base, edits = locked.draw(scene.base, origin, r, src, cams[j], ids, TINT)
            for row, edit in zip(questions, edits, strict=True):
                k = row["query"]
                pred = cams[j].project(paths[k][1])[0]
                ctrl = result(base, edit, pred, np.array(row["target"]))
                rows.append(
                    {
                        "query": k,
                        "view": j,
                        "probe": ctrl,
                        "front": row["scores"]["front"],
                    }
                )
        metrics = summarize([{m: row[m] for m in ("probe", "front")} for row in rows])
        audit.append({"id": rec["id"], "metrics": metrics, "rows": rows})
        print(rec["class"], metrics["probe"], flush=True)
    summary = summarize([s["metrics"] for s in audit])
    interval = {k: compare(audit, "probe", "front", k) for k in summary["probe"]}
    print(summary, interval)
    Path("run/motion_anchor_probe.json").write_text(
        json.dumps(
            {"summary": summary, "comparison": interval, "results": audit},
            allow_nan=False,
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
