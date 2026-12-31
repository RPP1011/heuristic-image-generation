"""Post hoc failure counts and independent replay of five-byte decisions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import sightline as sl
from . import view3d as v
from .anchor_replay import load
from .return_eval import CACHE, CUT, OUT, report


def classify(a, b):
    if a["scores"]["combined"] >= CUT["combined"] and a["peak"] >= 8:
        return "leak"
    if b["local"] < 8:
        return "no_local_signal"
    if b["scores"]["combined"] < CUT["combined"]:
        return "suppressed"
    return "success"


def check(i, rec):
    scene, o, r, cams = load(i, rec, split="return", cache=CACHE)
    src = [cams[j] for j in v.SOURCE]
    rows = rec["rows"]
    calls = 0
    unavoidable = []
    for a in rows:
        t = rec["records"][a["query"]]
        show, d = sl.decision(
            scene.base, o, r, src, cams[a["view"]], t["path"], t["direction"]
        )
        assert np.isclose(d["score"], a["scores"]["combined"], rtol=0, atol=1e-7)
        assert show == (a["scores"]["combined"] >= CUT["combined"])
        unavoidable.append(d["cosine"] - 0.30 >= CUT["combined"])
        calls += 1
    hidden = [a for a in rows if not a["visible"]]
    angles = []
    for j in v.TARGET:
        cosine = sl.unit(src[0].center - o) @ sl.unit(cams[j].center - o)
        angles.append(float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))))
    pairs = [(rows[u], rows[w]) for u, w in rec["episodes"]]
    leaks = [u for u, w in rec["episodes"] if classify(rows[u], rows[w]) == "leak"]
    return {
        "leaks_even_if_fully_blocked": sum(unavoidable[u] for u in leaks),
        "strict_leaks": sum(rows[u]["blockers"] >= 3 for u in leaks),
        "strict_leaks_even_if_fully_blocked": sum(
            unavoidable[u] and rows[u]["blockers"] >= 3 for u in leaks
        ),
        "id": rec["id"],
        "category": rec["class"],
        "degrees_from_start": angles,
        "replayed": calls,
        "hidden": len(hidden),
        "strict_hidden": sum(a["blockers"] >= 3 for a in hidden),
        "always_success": sum(a["peak"] < 8 and b["local"] >= 8 for a, b in pairs),
        "episodes": len(pairs),
        "outcomes": dict(Counter(classify(a, b) for a, b in pairs)),
    }


def main():
    data = json.loads(OUT.read_text())
    scenes = data["scenes"]
    assert report(scenes) == data["summary"]
    checks = [check(i, rec) for i, rec in enumerate(scenes)]
    totals = {
        key: sum(t[key] for t in checks)
        for key in (
            "replayed",
            "hidden",
            "strict_hidden",
            "always_success",
            "episodes",
            "leaks_even_if_fully_blocked",
            "strict_leaks",
            "strict_leaks_even_if_fully_blocked",
        )
    }
    totals["outcomes"] = dict(sum((Counter(t["outcomes"]) for t in checks), Counter()))
    print(totals)
    Path("run/motion_return_checks.json").write_text(
        json.dumps({"totals": totals, "scenes": checks}, indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
