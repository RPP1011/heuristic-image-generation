"""Post hoc sensitivity to the segmented photo reference and ambiguous occlusions."""

import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import probes
from . import view3d as v
from .clearance_eval import OUT
from .clearance_replay import load
from .clearance_report import aggregate, score
from .return_eval import questions


def audit(rec):
    _, _, r, src, cams = load(rec)
    pts = probes.read(rec["id"])
    idx, xy = questions(pts, src[0], r, 18)
    np.testing.assert_allclose(xy, [t["click"] for t in rec["commands"]])
    rows = []
    detail = []
    for j in v.TARGET:
        uv, vis = probes.projection(pts, cams[j], r)
        _, z = cams[j].project(pts)
        inside = (z > 0) & ((uv >= 1) & (uv < 127)).all(1)
        cells = np.rint(uv[inside])
        depths = z[inside]
        tree = cKDTree(cells)
        for row in rec["rows"]:
            if row["view"] != j:
                continue
            p = idx[row["query"]]
            assert row["visible"] == vis[p]
            near = tree.query_ball_point(np.rint(uv[p]), 1, p=np.inf)
            gaps = (z[p] - depths[near]) / r
            strong = int(np.sum(gaps > 0.03))
            if row["visible"] or strong >= 3:
                rows.append(row)
            if not row["visible"]:
                detail.append(
                    {
                        "view": j,
                        "query": row["query"],
                        "max_gap": float(gaps.max()),
                        "closer": strong,
                    }
                )
    temp = {**rec, "rows": rows}
    temp["report"] = score(temp)
    return temp, {"key": rec["key"], "hidden": detail}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    source = json.loads(OUT.read_text())["scenes"]
    cases, details = zip(
        *(audit(x) for x in source if x["domain"] == "photo"), strict=True
    )
    summary = aggregate(cases)
    OUT.with_name("motion_clearance_checks.json").write_text(
        json.dumps({"summary": summary, "scenes": details}, allow_nan=False, indent=1)
        + "\n"
    )
    print(summary["counts"], summary["differences"]["combined-previous"])
