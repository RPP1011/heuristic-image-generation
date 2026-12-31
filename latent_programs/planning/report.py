"""Matched rollouts, additive explanations and frozen-descendant interventions."""

import base64
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.special import softmax

from planning.data import ROOT
from planning.model import Planner

PROMPTS = Path("fullscene/examples.txt").read_text().splitlines()


def png(image):
    dst = io.BytesIO()
    image.save(dst, format="PNG")
    return "data:image/png;base64," + base64.b64encode(dst.getvalue()).decode()


def entry(e, weight, muted):
    a, b = e["choice"], e["alternative"]
    g = a["grammar"]
    role = a["roles"]
    words = [
        [s["term"], weight * (s["contribution"] - t["contribution"])]
        for s, t in zip(a["intent"]["terms"], b["intent"]["terms"], strict=True)
    ]
    scores = list(e["scores"].values())
    np.testing.assert_allclose(sum(v for _, v in words), scores[-1], atol=1e-5)
    np.testing.assert_allclose(sum(scores), e["log_odds"], atol=1e-6)
    assert e["interval"][0] <= e["draw"] < e["interval"][1]
    return {
        "id": a["id"],
        "runner": b["id"],
        "p": a["p"],
        "q": b["p"],
        "scores": np.round(scores, 6).tolist(),
        "parent": g["parent"],
        "support": g["support"],
        "neighbor": role["rule"]
        + " "
        + role.get("unit", "")
        + " "
        + ", ".join(map(str, role.get("inputs", []))),
        "hits": role["support"],
        "words": [[k, round(v, 6)] for k, v in words],
        "path": e["path"],
        "muted": muted,
        "draw": e["draw"],
        "interval": e["interval"],
        "quadrant": g["quadrant"],
    }


def compare(m, text, seed):
    g, p, r = m.generate(text, seed, inspect=True)
    base, original, _ = m.generate(text, seed, variant="original")
    mute, q, _ = m.generate(text, seed, mute=("intent",))
    assert p["layout"] == original["layout"] == q["layout"]
    row = {
        "text": text,
        "seed": seed,
        "layout": p["layout"],
        "images": {},
        "splits": {},
    }
    metrics = {}
    for key, grid in [("plan", g), ("base", base), ("muted", mute)]:
        im = m.decode(grid)
        row["images"][key] = png(im)
        metrics[key] = hashlib.sha256(im.tobytes()).hexdigest()
    for n in [8, 16]:
        probes = []
        entries = []
        alternative = deepcopy(p)
        for y, x in np.ndindex((n, n)):
            obs = r[n][y * n + x]
            e = m.explain(p, r, n, y, x)
            muted = q["splits"][str(n)][y][x]
            item = entry(e, p["weights"][str(n)][3], muted)
            entries.append(item)
            alternative["splits"][str(n)][y][x] = item["runner"]
            # Remove only the local text term, holding incoming evidence fixed.
            v = softmax(obs["logits"][:, :3].sum(1))
            local = (obs["draw"] > v.cumsum()).sum()
            probes.append(
                [
                    item["id"] != local,
                    item["id"] != muted,
                    0.5 * abs(obs["prob"] - v).sum(),
                ]
            )
        # With other decisions fixed, descendants of two same-level splits do not
        # overlap. Assemble all alternatives on a single sheet for the viewer.
        row["images"]["swap" + str(n)] = png(m.decode(m.replay(alternative)))
        row["splits"][str(n)] = entries
        metrics[str(n)] = dict(
            zip(
                ["direct", "rollout", "tv"],
                np.mean(probes, axis=0).tolist(),
                strict=True,
            )
        )
    return row, {"program": p, "audit": metrics}


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    m = Planner()
    rows = []
    records = []
    for seed in range(3):
        for text in PROMPTS:
            row, r = compare(m, text, seed)
            rows.append(row)
            records.append(r)
        print(seed, len(rows), flush=True)
    Path("run/plan_draws.jsonl").write_text(
        "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
            for r in records
        )
    )
    (ROOT / "rows.json").write_text(
        json.dumps(rows, separators=(",", ":"), allow_nan=False)
    )
    build()


def build():
    template = Path(__file__).with_name("viewer.html").read_text()
    data = (ROOT / "rows.json").read_text().replace("</", "<\\/")
    (ROOT / "inspector.html").write_text(template.replace("/*DATA*/[]", data))


if __name__ == "__main__":
    main()
