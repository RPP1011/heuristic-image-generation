"""Replay the full two-layer subset of reserved COCO edges through the compiler."""

import json
from pathlib import Path

import numpy as np

from clarity.adjacent import Adjacent
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP
from relations.data import vector
from relations.model import RelationModel, reflow


def measure(layers, actual):
    def box(layer):
        x, y = layer["center"]
        w, h = layer["size"]
        return x - w / 2, y - h / 2, w, h

    predicted = vector(*map(box, layers))
    return np.abs(np.array(predicted) - actual).tolist()


def run():
    model = RelationModel()
    inputs = read_data(ZIP, ARCHIVE, "annotations/captions_train2017.json")
    words = {r["id"]: r["caption"] for r in inputs["annotations"]}
    trials = []
    counts = {}
    for s in Path("run/relation_trials.jsonl").read_text().splitlines():
        r = json.loads(s)
        if r["split"] != "novel":
            continue
        prompt = words[r["caption"]]
        labels, edges = model.reader.read(prompt)
        reason = ""
        if len(labels) != 2 or len(edges) != 1:
            reason = "multiple mentions"
        elif labels != [r["a"], r["b"]]:
            raise AssertionError("parser drift")
        else:
            seed = r["caption"]
            q = model.compile(prompt, seed)
            if q.get("fallback"):
                reason = "count"
            elif not q["edges"]:
                reason = "no link"
        counts[reason or "edited"] = counts.get(reason or "edited", 0) + 1
        if reason:
            continue
        base = Adjacent.compile(model, prompt, seed)
        assert base["layers"] == q["base"]
        control = {**q, "edges": [{**q["edges"][0], "vector": [-1.0, 0.0, 0.0]}]}
        outputs = {"original": base, "fixed_edge": reflow(control), "learned": q}
        loss = {k: measure(p["layers"], r["target"]) for k, p in outputs.items()}
        trials.append(
            {"image": r["image"], "caption": r["caption"], "loss": loss, "program": q}
        )
    print(counts)
    out = {"counts": counts}
    for subset in ("all", "soft", "hard"):
        rows = [
            r
            for r in trials
            if subset == "all"
            or bool(r["program"]["edges"][0]["hard"]) == (subset == "hard")
        ]
        if not rows:
            continue
        errors = {k: np.array([r["loss"][k] for r in rows]) for k in rows[0]["loss"]}
        result = {
            "count": len(rows),
            "mae": {
                k: [float(x.mean()), *x.mean(0).tolist()] for k, x in errors.items()
            },
        }
        _, indices = np.unique([r["image"] for r in rows], return_inverse=True)
        size = np.bincount(indices)
        rng = np.random.default_rng(403)
        draws = rng.integers(len(size), size=(2500, len(size)))
        for k in ("original", "fixed_edge"):
            delta = (errors[k] - errors["learned"]).mean(1)
            sample = np.bincount(indices, weights=delta)[draws].sum(1) / size[
                draws
            ].sum(1)
            result["gain_vs_" + k] = [
                float(delta.mean()),
                *np.percentile(sample, [2.5, 97.5]).tolist(),
            ]
        print(subset, result)
        out[subset] = result
    Path("run/relation_layout.json").write_text(json.dumps(out, indent=2) + "\n")
    Path("run/relation_layout.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in trials)
    )


if __name__ == "__main__":
    run()
