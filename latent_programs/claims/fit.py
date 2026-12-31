"""Fit fixed and regrouped poses with the same local motif encoder and geometry."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from consensus.data import ROOT as OLD
from consensus.fit import pose
from consensus.weights import shared
from contours.fit import view
from discovery.learn import quantize
from discovery.review import SET
from distinctive.data import ROOT as PRIOR
from knowledge.fetch import digest
from paths.data import LOCAL
from recurrence.data import ROOT as EARLY
from recurrence.fit import group
from referents.fit import candidates
from transport.fit import save

from .data import CACHE, FIXED, GROUPS, ROOT
from .propose import proposal, removed


def encode(image, alpha, variation):
    motifs, zeros = shared()
    state = quantize(image, alpha, zeros, motifs.reshape(64, 16))
    noise = (
        np.rint(variation.reshape(48, 4, 48, 4).mean((1, 3)) / 3)
        .clip(0, 31)
        .astype("i1")
    )
    return np.concatenate([state, noise[..., None]], axis=-1)


def observe(item):
    uid, (w, _) = item
    return view(item, lambda *_: proposal(uid, w))


def estimate(g, w, k, key, count, ctx, items):
    p, t, nodes = pose(
        g,
        lambda uid: proposal(uid, w),
        f"{key}-{w}-{k}.npz",
        count,
        ctx,
        folder=CACHE,
        encoder=encode,
    )
    p[-1]["claims"] = [items[v.uid] for v, _ in g]
    p[-1]["scores"] = [v.score for v, _ in g]
    return p, t, nodes


def observations(w, records, items, base):
    @lru_cache(maxsize=96)
    def scene(uid):
        priority, rep, contrast, gap, structure = records[uid]
        v = observe((uid, (w, priority)))
        a = (
            v.score
            - 0.39 * priority
            + 2.25 * rep
            + 1.32 * contrast
            - 0.58 * gap
            + 1.7 * np.clip(structure, -0.8, 0.8)
        )
        rank, isolated, language, loss, _ = items[uid]
        gross = 0.68 * a + 1.35 * np.clip(rank, -2.5, 2.5) + isolated
        return replace(v, score=float(gross + 1.10 * language - 5.0 * loss))

    pool = [scene(uid) for uid in candidates(records)]
    if not base:
        assert len(pool) == 8 and set(records) == set(SET["lessons"][w])
    return pool, scene


def term(job):
    cv2.setNumThreads(1)
    w, records, items, old, traces, contexts, base = job
    pool, scene = observations(w, records, items, base)
    out = []
    for i, (previous, alternative, ctx, t) in enumerate(
        zip(old, group(pool), contexts, traces, strict=True)
    ):
        same = [
            (scene(uid), flip)
            for uid, flip in zip(previous["sources"], previous["mirror"], strict=True)
        ]
        out.append(
            [
                estimate(g, w, i, key, t if base else None, ctx, items)
                for key, g in zip(GROUPS[1:], [same, alternative], strict=True)
            ]
        )
    return w, out


def snapshot():
    return {
        str(p): digest(p)
        for folder in [LOCAL, FIXED, ROOT]
        for p in [folder / "base.npz", folder / "base-sources.json"]
    }


def predictors():
    data = {}
    with np.load(OLD / "sources.npz") as f:
        iso = {
            (k, w): float(r[-1])
            for k, w, r in zip(f["ids"], f["words"], f["scores"], strict=True)
        }
    for name in ["fit", "lessons-evidence"]:
        with np.load(PRIOR / (name + ".npz")) as f:
            data.update(
                {
                    (k, w): float(r[1])
                    for k, w, r in zip(f["ids"], f["words"], f["rank"], strict=True)
                }
            )
    with np.load(ROOT / "sources.npz") as f:
        output = {}
        for uid, w, cues, terms in zip(
            f["ids"], f["words"], f["cues"], f["terms"], strict=True
        ):
            output[uid, w] = [
                data[uid, w],
                iso[uid, w],
                *cues.tolist(),
                [str(t) for t in terms[1:] if t],
            ]
    assert len(output) == 3052
    return output


def run():
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    FIXED.mkdir(exist_ok=True, parents=True)
    removed()
    cues = predictors()
    old = json.loads((OLD / "maps.json").read_bytes())
    maps = {}
    for split, phase in [("fit", "base"), ("lessons", "lessons")]:
        records = json.loads((EARLY / (split + "-scores.json")).read_bytes())
        meta = json.loads((LOCAL / (phase + "-sources.json")).read_bytes())
        with np.load(LOCAL / (phase + ".npz")) as f:
            names, contexts = f["words"], f["contexts"]
        jobs = [
            (
                w,
                d,
                {u: cues[u, w] for u in d},
                meta[w],
                old[w]["isolated"],
                contexts[names == w],
                phase == "base",
            )
            for w, d in sorted(records.items())
        ]
        batches = []
        words = []
        meshes = [[], []]
        with ProcessPoolExecutor(2) as pool:
            for w, items in pool.map(term, jobs):
                maps[w] = {GROUPS[0]: old[w]["isolated"]}
                for i, key in enumerate(GROUPS[1:]):
                    maps[w][key] = [r[i][1] for r in items]
                    meshes[i].extend(r[i][2] for r in items)
                words.extend([w] * len(items))
                batches.append((w, [[s[0] for s in pair] for pair in items]))
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        for i, folder in enumerate((FIXED, ROOT)):
            save(batches, phase, folder, i)
            np.savez_compressed(
                folder / (phase + "-mesh.npz"), words=words, nodes=meshes[i]
            )
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
