"""Evaluation only. Did the two source frames actually witness the obstruction?"""

import json
from collections import Counter

import cv2
import numpy as np

from . import occlusion_movi, source
from . import view3d as v
from .appearance_eval import DEST, OUT, TIMES
from .geometry import rotations
from .occlusion_movi import FRAMES
from .return_eval import episodes
from .shield_data import DIGESTS


def visibility(rec, item):
    assert rec["id"] == item["id"]
    cams = [
        v.Camera(q * [-1, 1, -1], c, np.full(2, item["focal"]), np.full(2, 63.5), 0.0)
        for q, c in zip(rotations(item["quat"]), item["pose"], strict=True)
    ]
    orient = rotations(item["attitudes"].reshape(-1, 4)).reshape(-1, 24, 3, 3)
    clicks, labels, points, _ = occlusion_movi._select(item, cams[0], orient, 18)
    np.testing.assert_array_equal(clicks, [a["click"] for a in rec["commands"]])
    centers = item["centers"][labels - 1]
    rot = orient[labels - 1]
    local = np.einsum("ni,nij->nj", points - centers[:, 0], rot[:, 0])
    states = []
    for t, cam in enumerate(cams):
        xyz = np.einsum("nj,nij->ni", local, rot[:, t]) + centers[:, t]
        uv, z = cam.project(xyz)
        valid = (z > 0) & ((uv >= 0) & (uv < 128)).all(1)
        x, y = np.rint(uv).astype(int).clip(0, 127).T
        same = item["seg"][t, y, x] == labels
        dist = np.linalg.norm(xyz - cam.center, axis=1)
        match = np.abs(item["depth"][t, y, x] - dist) < 0.02 * dist
        states.append(np.where(valid, (same & match).astype(int), -1))
    a = np.stack(states)
    for row in rec["rows"]:
        assert a[FRAMES[row["view"]], row["query"]] == int(row["visible"])
    return a


def audit(rec, item, trial):
    a = visibility(rec, item)
    results = []
    for u, w in episodes(rec["rows"]):
        left, right = rec["rows"][u], rec["rows"][w]
        t = FRAMES[left["view"]]
        k = left["query"]
        p = int(np.searchsorted(TIMES, t))
        nearby = a[TIMES[p - 1 : p + 1], k]
        n = int((nearby == 0).sum())
        q = trial["rows"][u]["scores"]["linear"]
        b = trial["rows"][w]["scores"]["linear"]
        status = (
            "leak"
            if q >= -35 and left["base"]["peak"] >= 8
            else "suppressed"
            if b < -35
            else "miss"
            if right["base"]["local"] < 8
            else "pass"
        )
        results.append(
            {
                "query": k,
                "hidden": t,
                "back": FRAMES[right["view"]],
                "bracket": nearby.tolist(),
                "hidden_neighbors": n,
                "outcome": status,
                "error": [-q, -b],
                "states": a[:, k].tolist(),
            }
        )
    return {"key": rec["key"], "episodes": results}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    original = {x["key"]: x for x in json.loads(OUT.read_text())["scenes"]}
    trials = {x["key"]: x for x in json.loads(DEST.read_text())["scenes"]}
    scenes = []
    for shard, digest in DIGESTS.items():
        assert source.get("test", shard) == digest
        for i, item in enumerate(source.scenes("test", shard, diagnostic=True)):
            key = f"{shard}_{i:02d}"
            scenes.append(audit(original[key], item, trials[key]))
    rows = [r for s in scenes for r in s["episodes"]]
    result = {
        n: dict(Counter(r["outcome"] for r in rows if r["hidden_neighbors"] == n))
        for n in range(3)
    }
    print(result, Counter(tuple(r["bracket"]) for r in rows))
    DEST.with_name("motion_appearance_checks.json").write_text(
        json.dumps({"neighbors": result, "scenes": scenes}, indent=1) + "\n"
    )
