"""Post-hoc identity retention test on the fixed rotation cohort. No fitting."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .capacity import project
from .observe import fields
from .program import WEIGHTS, Linear, Vocabulary, pack, points, unpack
from .recognize import evaluate
from .reidentify import rerank, scores
from .rotate_data import trials

ROOT = Path("run")


def galleries(cases):
    with np.load(WEIGHTS, allow_pickle=False) as w:
        codecs = {key: Vocabulary(w, key) for key in ("learned", "grid")}
        codecs["linear"] = Linear(w)
    clouds = {name: [] for name in ("field", *codecs)}
    codes = {name: [] for name in codecs}
    for case in cases:
        density = fields(case.a)
        clouds["field"].append(points(density)[0])
        for name, model in codecs.items():
            packed = pack(project(model, density))
            codes[name].append(packed.hex())
            clouds[name].append(points(model.decode(unpack(packed)))[0])
    return clouds, codes


def compact(result):
    return {
        k: result[k]
        for k in ("top1", "top5", "mrr", "mean_rank", "median_rank", "ranks")
    }


def measure(job):
    name, source, target, order = job
    result = evaluate(source, target)
    assert result["gallery_order"] == order
    methods = result["methods"]
    out = {key: compact(value) for key, value in methods.items()}
    out["geometry"]["top10"] = methods["geometry"]["top10"]
    return name, out


def compare(a, b, idx):
    delta = (np.array(a["ranks"]) == 1).astype(int) - (np.array(b["ranks"]) == 1)
    return {
        "gain": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "interval": np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
    }


def main():
    cases = trials(True)
    raw = json.loads((ROOT / "assembly_identity.json").read_text())
    assert raw["ids"] == [case.row for case in cases]
    target = [c.b for c in cases]
    clouds, codes = galleries(cases)
    results = {"raw": {k: compact(v) for k, v in raw["methods"].items()}}
    jobs = []
    for key in ("learned", "linear", "field", "grid"):
        jobs.append((key, clouds[key], target, raw["gallery_order"]))
        jobs.append(
            (key + "_512", [x[::4] for x in clouds[key]], target, raw["gallery_order"])
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name, methods in pool.map(measure, jobs):
            print(name, methods["geometry"]["top1"], flush=True)
            results[name] = methods
        for name in ("learned", "linear"):
            prior = results[name]["geometry"]
            short = [
                (t, [(sid, clouds[name][sid]) for sid in row[:5]])
                for t, row in zip(target, prior["top10"], strict=True)
            ]
            ranked = list(pool.map(rerank, short))
            ranks = []
            for i, order in enumerate(ranked):
                ids = [r["index"] for r in order]
                ranks.append(ids.index(i) + 1 if i in ids else prior["ranks"][i])
            results[name]["rerank"] = {
                **scores(ranks),
                "top5_ids": [[r["index"] for r in seq] for seq in ranked],
            }
            print(name, "rerank", results[name]["rerank"]["top1"], flush=True)
    idx = np.random.default_rng(991).integers(len(cases), size=(10000, len(cases)))
    paired = {}
    for method, contrasts in {
        "geometry": [
            ("field", "raw"),
            ("learned", "field"),
            ("linear", "field"),
            ("grid", "field"),
            ("learned", "raw"),
            ("linear", "raw"),
            ("learned", "linear"),
            ("learned", "grid"),
        ]
        + [(k + "_512", k) for k in clouds],
        "rerank": [("learned", "raw"), ("linear", "raw"), ("learned", "linear")],
    }.items():
        paired[method] = {
            a + "-" + b: compare(results[a][method], results[b][method], idx)
            for a, b in contrasts
        }
    report = {
        "ids": raw["ids"],
        "source_counts": [len(c.a) for c in cases],
        "target_counts": [len(c.b) for c in cases],
        "baseline": "run/assembly_identity.json",
        "codes": codes,
        "results": results,
        "paired_top1": paired,
    }
    (ROOT / "assembly_compressed_id.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
