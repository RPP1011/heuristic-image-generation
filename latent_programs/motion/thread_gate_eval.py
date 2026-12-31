"""Score suppression without refitting, recomputing tracks or changing renders."""

import hashlib
import json

import numpy as np

from . import strip, thread, thread_gate
from .shield_report import paired, rank
from .thread_eval import CACHE, OUT, STAGES, file

RULES = ("always", "mean", "ordered", "matched", "oracle")


def read(scene):
    raw = (CACHE / (scene["key"] + ".hlm")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == scene["sha256"]
    return strip.read(raw)


def score(scene):
    model = read(scene)
    signals = [
        thread_gate.evidence(model, thread.bind(model, c["codes"]["consensus"]))
        for c in scene["commands"]
    ]
    result = {}
    for method in RULES:
        events = []
        pairs = []
        for k, cues in enumerate(signals):
            blocked = None
            done = False
            for view in scene["views"]:
                v = view["rows"][k]
                if not v["seen"] and not v["blocked"]:
                    continue
                if method in cues:
                    show, risk = thread_gate.decide(cues[method], view["t"])
                else:
                    show = method == "always" or v["seen"]
                    risk = float(not show)
                _, _, _, hit, peak = v["scores"]["consensus"]
                events.append((v["seen"], risk, show and hit, not show or peak < 8))
                if v["blocked"]:
                    blocked = len(events) - 1
                if v["seen"] and blocked is not None and not done:
                    pairs.append((blocked, len(events) - 1))
                    done = True
        y, risk, hit, quiet = np.array(events).T
        y = y.astype(bool)
        state = rank(y, -risk)
        if y.any():
            state["hit"] = float(hit[y].mean())
        if (~y).any():
            state["quiet"] = float(quiet[~y].mean())
        state["returns"] = sum(int(quiet[i] and hit[j]) for i, j in pairs)
        result[method] = state
    return {
        "key": scene["key"],
        "pairs": len(pairs),
        "stats": result,
        "cues": [{k: a.round(5).tolist() for k, a in d.items()} for d in signals],
    }


def report(stage):
    rows = [score(s) for s in json.loads(file(stage).read_text())["scenes"]]
    info = {"pairs": sum(s["pairs"] for s in rows)}
    for method in RULES:
        data = [s["stats"][method] for s in rows]
        info[method] = {
            k: float(np.mean([d[k] for d in data if k in d]))
            for k in ("hit", "quiet", "reject93")
        }
        info[method]["returns"] = sum(d["returns"] for d in data)
    print(stage, info)
    diffs = {
        m: {
            k: paired(
                [
                    s["stats"]["matched"][k] - s["stats"][m][k]
                    for s in rows
                    if k in s["stats"][m]
                ]
            )
            for k in ("hit", "reject93", "quiet")
        }
        for m in ("always", "mean", "ordered")
    }
    return {"summary": info, "diff": diffs, "scenes": rows}


if __name__ == "__main__":
    result = {stage: report(stage) for stage in STAGES}
    OUT.with_name("motion_thread_gate.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
