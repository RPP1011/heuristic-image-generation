"""Fit both controls, holding the earlier language and geometry machinery fixed."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from claims.data import ROOT as OLD
from claims.fit import encode, observations, predictors
from claims.propose import proposal, removed
from consensus.fit import pose
from knowledge.fetch import digest
from recurrence.data import ROOT as EARLY
from recurrence.fit import group
from transport.fit import save

from .data import CACHE, GROUPS, ROOT, SHIFT


def ordered(pool, deltas, idx):
    return group([replace(v, score=v.score + float(deltas[v.uid][idx])) for v in pool])


def term(job):
    cv2.setNumThreads(1)
    w, records, items, old, traces, contexts, base, features = job
    pool, _ = observations(w, records, items, base)
    deltas = {uid: r["increments"] for uid, r in features.items()}
    for v in pool:
        features[v.uid]["previous"] = v.score
    alternatives = [list(ordered(pool, deltas, j)) for j in range(4)]
    out = []
    for k, (prior, t, ctx, original, shape, shift, real) in enumerate(
        zip(old, traces, contexts, *alternatives, strict=True)
    ):
        assert [v.uid for v, _ in original] == prior["sources"]
        assert [bool(f) for _, f in original] == prior["mirror"]
        np.testing.assert_array_equal([v.score for v, _ in original], prior["scores"])
        pair = []
        for key, chosen in zip(GROUPS[1:], [shift, real], strict=True):
            p, trace, nodes = pose(
                chosen,
                lambda uid: proposal(uid, w),
                f"{key}-{w}-{k}.npz",
                t if base else None,
                ctx,
                folder=CACHE,
                encoder=encode,
            )
            p[-1].update(
                scores=[v.score for v, _ in chosen],
                evidence=[features[v.uid] for v, _ in chosen],
                shape_only=[v.uid for v, _ in shape],
            )
            pair.append((p, trace, nodes))
        out.append(pair)
    return w, out, features


def snapshot():
    return {
        str(p): digest(p)
        for folder in [OLD, SHIFT, ROOT]
        for p in [
            folder / "base.npz",
            folder / "base-sources.json",
            folder / "base-mesh.npz",
        ]
    }


def run():
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    SHIFT.mkdir(exist_ok=True, parents=True)
    removed()
    cues = predictors()
    old = json.loads((OLD / "maps.json").read_bytes())
    with np.load(ROOT / "sources.npz") as f:
        data = {
            (uid, w): {"increments": d.tolist(), "measures": v.tolist()}
            for uid, w, d, v in zip(
                f["ids"], f["words"], f["delta"], f["values"], strict=True
            )
        }
    assert data.keys() == cues.keys()
    maps, inputs = {}, {}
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
                old[w]["regrouped"],
                contexts[names == w],
                phase == "base",
                {u: data[u, w] for u in d},
            )
            for w, d in sorted(records.items())
        ]
        batches = []
        words = []
        meshes = [[], []]
        with ProcessPoolExecutor(3) as pool:
            for w, items, features in pool.map(term, jobs):
                inputs[w] = features
                maps[w] = {GROUPS[0]: old[w]["regrouped"]}
                for i, key in enumerate(GROUPS[1:]):
                    maps[w][key] = [r[i][1] for r in items]
                    meshes[i].extend(r[i][2] for r in items)
                words.extend([w] * len(items))
                batches.append((w, [[s[0] for s in pair] for pair in items]))
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        for i, folder in enumerate((SHIFT, ROOT)):
            save(batches, phase, folder, i)
            np.savez_compressed(
                folder / (phase + "-mesh.npz"), words=words, nodes=meshes[i]
            )
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    for name, d in [("retention", before), ("maps", maps), ("candidates", inputs)]:
        (ROOT / (name + ".json")).write_text(
            json.dumps(d, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    run()
