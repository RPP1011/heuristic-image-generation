"""Pair two categorical samplers locally without making arbitrary label order dominate edits."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from planning.model import Planner


def maximal(p, q, chosen, u):
    """X~p already drawn. Reuse X when possible, otherwise draw from excess mass in q."""
    b = np.arange(len(chosen))
    keep = u[:, 0] * p[b, chosen] < q[b, chosen]
    excess = (q - p).clip(min=0)
    cdf = excess.cumsum(1)
    other = (cdf <= u[:, 1, None] * cdf[:, [-1]]).sum(1).clip(max=q.shape[1] - 1)
    return np.where(keep, chosen, other)


class Pair:
    """Reference must be an ordinary unforced sample with its layout held fixed."""

    def __init__(self, program, reports):
        if program["forced"] or program.get("coupled"):
            raise ValueError("reference must be a direct draw")
        self.original = program
        self.reports = reports
        self.rng = np.random.default_rng([program["seed"], 80884])
        self.audit = []

    def __call__(self, n, y, x, q):
        obs = [self.reports[n][k] for k in y * n + x]
        old = np.asarray(self.original["splits"][str(n)])[y, x]
        p = np.stack([s["prob"] for s in obs])
        without = softmax(np.stack([s["logits"][:, :3].sum(1) for s in obs]), axis=1)
        u = self.rng.random((len(y), 2))
        current = maximal(p, q, old, u)
        direct = maximal(p, without, old, u)
        self.audit.extend(zip(old != direct, old != current, strict=True))
        return current


def main():
    model = Planner()
    outputs = []
    for line in Path("run/plan_draws.jsonl").read_text().splitlines():
        r = json.loads(line)
        text, seed = (r["program"][k] for k in ("text", "seed"))
        g, p, trace = model.generate(text, seed, inspect=True)
        assert p["splits"] == r["program"]["splits"]
        pair = Pair(p, trace)
        h, _, _ = model.generate(text, seed, mute=("intent",), couple_to=pair)
        direct, rollout = np.mean(pair.audit, axis=0)
        result = {
            "text": text,
            "seed": seed,
            "direct": float(direct),
            "rollout": float(rollout),
            "cells": float(np.any(g != h, axis=2).mean()),
        }
        outputs.append(result)
    summary = {
        k: float(np.mean([row[k] for row in outputs]))
        for k in ("direct", "rollout", "cells")
    }
    print(summary)
    Path("run/plan_coupled.json").write_text(
        json.dumps({"mean": summary, "draws": outputs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
