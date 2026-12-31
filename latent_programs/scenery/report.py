"""Count detection changes and optionally verify an independent local render."""

import json
from pathlib import Path

from scenery.check import ROOT


def score(row):
    x, y, u, v = row["box"]
    target = extra = False
    for label, _, (a, b, c, d) in row["detections"]:
        if label != row["target"]:
            extra = True
        elif x <= (a + c) / 2 <= u and y <= (b + d) / 2 <= v:
            target = True
    return target, extra


def report(rows):
    plates = [r for r in rows if "variant" not in r]
    print(
        "Backgrounds with detections",
        sum(bool(r["detections"]) for r in plates),
        "/",
        len(plates),
    )
    groups = {}
    for variant in ("plain", "context"):
        scores = {r["target"]: score(r) for r in rows if r.get("variant") == variant}
        print(
            variant,
            len(scores),
            "target, extra category, target without extra",
            sum(t for t, e in scores.values()),
            sum(e for t, e in scores.values()),
            sum(t and not e for t, e in scores.values()),
        )
        groups[variant] = scores
    a, b = groups.values()
    assert a.keys() == b.keys()
    for before, after in [(a, b), (b, a)]:
        print(
            "plain-only" if before is a else "context-only",
            sorted(k for k in a if before[k][0] and not after[k][0]),
        )


if __name__ == "__main__":
    import sys

    rows = json.loads(Path("run/scene_readout.json").read_text())
    if "--verify" in sys.argv:
        local = json.loads((ROOT / "records.json").read_text())
        assert len(rows) == len(local) and all(
            a["tag"] == b["tag"] and a["sha"] == b["sha"] for a, b in zip(rows, local)
        )
        print(len(rows), "RGB hashes matched")
    report(rows)
