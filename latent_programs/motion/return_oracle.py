"""Diagnostic only. Substitute reference depth at the click after evaluation."""

import json
from pathlib import Path

import numpy as np

from . import anchor, facing, probes
from . import sightline as sl
from . import view3d as v
from .anchor_replay import load
from .return_eval import CACHE, CUT, OUT, metrics, questions


def diagnostic(i, rec):
    scene, o, r, cams = load(i, rec, split="return", cache=CACHE)
    src = [cams[j] for j in v.SOURCE]
    pts = probes.read(rec["id"])
    idx, clicks = questions(pts, src[0], r)
    commands = []
    for p, click, t in zip(idx, clicks, rec["records"], strict=True):
        np.testing.assert_allclose(click, t["click"])
        path = anchor.center(pts[p], o, r)
        key = anchor.unpack(path)[0]
        clipped = bool((np.abs((pts[p] - o) * (128 / r) + 127.5 - key) > 0.50001).any())
        radial = (key - 127.5) / 128
        _, prior = facing.predict(scene.base, o, r, src, src[0], path)
        plane = np.asarray(t["plane"]) * t["reliability"]
        direction = sl.pack(prior["facing"] + 2 * radial + 0.5 * plane)
        commands.append({"path": path, "direction": direction, "clipped": clipped})
    out = []
    for a in rec["rows"]:
        k = a["query"]
        cmd = commands[k]
        _, d = sl.decision(
            scene.base, o, r, src, cams[a["view"]], cmd["path"], cmd["direction"]
        )
        out.append(
            {**a, "scores": {"combined": d["score"], "depth": 2 * d["clear"] - 1}}
        )

    # Compare decision statistics alone. Changing the path also changes the
    # selected codes, so do not use original pixel energies for this analysis.
    def summary(rows):
        return {
            m: {
                k: x
                for k, x in metrics(rows, m).items()
                if k in ("auc", "recall", "reject", "return_gate")
            }
            for m in ("combined", "depth")
        }

    elig = [
        u
        for u, w in rec["episodes"]
        if rec["rows"][u]["peak"] >= 8
        and rec["rows"][u]["scores"]["combined"] >= CUT["combined"]
    ]
    fixed = sum(out[u]["scores"]["combined"] < CUT["combined"] for u in elig)
    return {
        "id": rec["id"],
        "original": summary(rec["rows"]),
        "reference": summary(out),
        "leaks": len(elig),
        "closed": fixed,
        "commands": commands,
        "reference_scores": [a["scores"] for a in out],
    }


def main():
    data = json.loads(OUT.read_text())
    cases = [diagnostic(i, rec) for i, rec in enumerate(data["scenes"])]
    sums = {k: sum(c[k] for c in cases) for k in ("closed", "leaks")}
    for case in ("original", "reference"):
        sums[case] = {
            m: {
                k: float(np.mean([c[case][m][k] for c in cases]))
                for k in cases[0][case][m]
            }
            for m in ("combined", "depth")
        }
    print(sums)
    Path("run/motion_return_oracle.json").write_text(
        json.dumps({"summary": sums, "scenes": cases}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
