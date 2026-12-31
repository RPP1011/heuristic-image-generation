"""Change source priority with cross-fitted word evidence, then recompute each pose."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from claims.data import ROOT as OLD
from claims.fit import encode, observations, predictors
from claims.propose import proposal, removed
from consensus.fit import pose
from integrity.data import ROOT as ALIGNED
from knowledge.fetch import digest
from recurrence.data import ROOT as EARLY
from recurrence.fit import group
from transport.fit import save

from .data import CACHE, ROOT

GROUPS = ["previous", "aligned", "memory"]
STRENGTH = 1.6


def term(job):
    cv2.setNumThreads(1)
    w, records, items, meta, traces, contexts, base, margins = job
    pool, _ = observations(w, records, items, base)
    scores = {v.uid: v.score for v in pool}
    augmented = [replace(v, score=v.score + STRENGTH * margins[v.uid]) for v in pool]
    out = []
    for k, (prior, t, ctx, g) in enumerate(
        zip(meta, traces, contexts, group(augmented), strict=True)
    ):
        assert all(
            scores[u] == p
            for u, p in zip(prior["sources"], prior["scores"], strict=True)
        )
        p, trace, nodes = pose(
            g,
            lambda uid: proposal(uid, w),
            f"{w}-{k}.npz",
            t if base else None,
            ctx,
            folder=CACHE,
            encoder=encode,
        )
        p[-1].update(
            scores=[v.score for v, _ in g],
            evidence=[
                {"previous": scores[v.uid], "margin": margins[v.uid]} for v, _ in g
            ],
        )
        out.append((p, trace, nodes))
    return w, out


def snapshot():
    return {
        str(p): digest(p)
        for folder in [OLD, ALIGNED, ROOT]
        for p in [
            folder / "base.npz",
            folder / "base-sources.json",
            folder / "base-mesh.npz",
        ]
    }


def run():
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    removed()
    cues = predictors()
    old = json.loads((ALIGNED / "maps.json").read_bytes())
    with np.load(ROOT / "specificity.npz") as f:
        margins = {
            (k, w): float(v)
            for k, w, v in zip(f["ids"], f["words"], f["margin"], strict=True)
        }
    assert margins.keys() == cues.keys()
    maps = {}
    for split, phase in [("fit", "base"), ("lessons", "lessons")]:
        records = json.loads((EARLY / (split + "-scores.json")).read_bytes())
        meta = json.loads((OLD / (phase + "-sources.json")).read_bytes())
        with np.load(OLD / (phase + ".npz")) as f:
            names, contexts = f["words"], f["contexts"]
        jobs = [
            (
                w,
                d,
                {u: cues[u, w] for u in d},
                meta[w],
                old[w]["previous"],
                contexts[names == w],
                phase == "base",
                {u: margins[u, w] for u in d},
            )
            for w, d in sorted(records.items())
        ]
        batches = []
        words = []
        meshes = []
        with ProcessPoolExecutor(2) as pool:
            for w, items in pool.map(term, jobs):
                maps[w] = {key: old[w][key] for key in GROUPS[:2]}
                maps[w]["memory"] = [v[1] for v in items]
                meshes.extend(v[2] for v in items)
                words.extend([w] * len(items))
                batches.append((w, [[v[0]] for v in items]))
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        save(batches, phase, ROOT, 0)
        np.savez_compressed(ROOT / (phase + "-mesh.npz"), words=words, nodes=meshes)
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    for name, d in [("retention", before), ("maps", maps)]:
        (ROOT / (name + ".json")).write_text(
            json.dumps(d, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    run()
