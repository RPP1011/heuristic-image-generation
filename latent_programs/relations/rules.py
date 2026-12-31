"""Additive log-odds over discrete geometric templates. No model training at inference."""

from pathlib import Path

import numpy as np

WEIGHTS = Path("run/relation_rules.npz")


def terms(a, b, bridge, kind="combined"):
    feature = ["prior"]
    if kind in ("nouns", "combined", "interactions"):
        feature += ["first " + a, "second " + b]
    if kind in ("phrase", "combined", "interactions"):
        feature += ["token " + w for w in sorted(set(bridge.split()))]
        if " " in bridge or not bridge:
            feature += ["phrase " + bridge]
    if kind == "interactions":
        feature += [
            "pair " + a + "|" + b,
            "first phrase " + a + "|" + bridge,
            "second phrase " + b + "|" + bridge,
        ]
    return feature


class Rules:
    def __init__(self, path=WEIGHTS):
        with np.load(path) as data:
            self.centers = data["centers"]
            self.table = dict(zip(data["keys"].tolist(), data["values"], strict=True))

    def predict(self, a, b, bridge):
        keys = [k for k in terms(a, b, bridge) if k in self.table]
        logits = np.stack([self.table[k] for k in keys])
        scores = logits.sum(0)
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        best, runner = map(int, np.argsort(-probs)[:2])
        return {
            "template": best,
            "runner": runner,
            "probability": float(probs[best]),
            "contributions": dict(
                zip(keys, (logits[:, best] - logits[:, runner]).tolist())
            ),
            "mean": (probs @ self.centers).tolist(),
        }
