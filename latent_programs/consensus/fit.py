"""Fit all pose programs with and without reordering the same support candidates."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import regions
from contours.fit import XY, average
from discovery.review import SET
from distinctive.data import ROOT as PRIOR
from knowledge.fetch import digest
from provenance.trace import digest as fingerprint
from provenance.trace import location
from quality.fit import encode
from recurrence.data import ROOT as BEFORE
from recurrence.fit import group, view
from recurrence.propose import support
from referents.fit import candidates
from transport.detail import study
from transport.fit import save

from .data import CACHE, FIXED, MODELS, ROOT
from .fusion import Q, fuse, geometry, silhouette, triangles


def pose(g, mask, filename, original, ctx, *, folder=CACHE, encoder=encode):
    (aligned, signed, _), maps, nodes, dense = geometry(g)
    alpha = silhouette(signed)
    assert alpha.max() >= 0.5
    ids = regions(aligned, alpha)
    image, q = fuse(aligned)
    variation = np.sqrt(average((aligned - average(aligned)) ** 2).mean(2))
    params = encoder(image, alpha, variation)
    assert np.array_equal(ids > 0, params[..., 7] > 0)
    inside = (params[..., 7] >= 16).repeat(4, 0).repeat(4, 1)
    assert inside.any()
    inner = (
        cv2.erode(
            inside.astype("uint8"),
            np.ones((9, 9), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    raw = np.stack([v.rgb[:, :: -1 if flip else 1] for v, flip in g])
    detail = (
        np.stack([study(x, inner) for x in [raw, aligned]]).tolist()
        if inner.any()
        else None
    )
    coeff = q[:, :, inside]
    assert np.all(coeff.sum(1) == Q)
    trace = {
        "pixels": int(inside.sum()),
        "inner": int(inner.sum()),
        "detail": detail,
        "mesh_hash": fingerprint(nodes),
        "bands": fingerprint(coeff),
    }
    quality = []
    for grids in (dense, maps):
        areas = triangles(grids)
        quality.append(
            [
                float((areas <= 0).mean()),
                float(areas.min()),
                float(np.linalg.norm(grids - XY, axis=-1).mean()),
            ]
        )
    row = {
        "sources": [v.uid for v, _ in g],
        "mirror": [flip for _, flip in g],
        "regions": int(ids.max()),
        "area": float(alpha.mean()),
        "min_weight": float(coeff.min() / Q),
        "max_weight": float(coeff.max() / Q),
        "band_means": (coeff.mean(-1) / Q).tolist(),
        "quality": quality,
    }
    assert len(set(row["sources"])) == 3
    if original:
        sites = np.stack(
            [
                location(mask(v.uid), flip, m, inside)
                for (v, flip), m in zip(g, maps, strict=True)
            ]
        )
        np.savez_compressed(folder / "maps" / filename, sites=sites, coeff=coeff)
        trace.update(
            file=filename,
            hash=fingerprint(sites, coeff),
            source_ids=row["sources"],
            singles=original["singles"],
            pairs=original["pairs"],
        )
    return (params, ctx, ids, row), trace, nodes


def term(job):
    cv2.setNumThreads(1)
    w, records, ranks, evidence, meta, stats, ctx, original = job

    @lru_cache(maxsize=96)
    def mask(k):
        return np.load(support(k, w))

    @lru_cache(maxsize=96)
    def source(k):
        p, repeat, contrast, gap, structure = records[k]
        v = view((k, (w, p)))
        value = (
            v.score
            - 0.39 * p
            + 2.25 * repeat
            + 1.32 * contrast
            - 0.58 * gap
            + 1.7 * np.clip(structure, -0.8, 0.8)
        )
        score = 0.68 * value + 1.35 * np.clip(ranks[k], -2.5, 2.5)
        return replace(v, score=float(score + evidence[k][-1]))

    samples = [source(k) for k in candidates(records)]
    if not original:
        assert len(samples) == 8 and set(records) == set(SET["lessons"][w])
    paths = [[], []]
    batches = []
    traces = {"previous": stats}
    for label in MODELS[1:]:
        traces[label] = []
    for j, (base, new) in enumerate(zip(meta, group(samples), strict=True)):
        old = [
            (source(k), flip)
            for k, flip in zip(base["sources"], base["mirror"], strict=True)
        ]
        entries = []
        for i, g in enumerate([old, new]):
            name = MODELS[i + 1]
            p, t, nodes = pose(
                g, mask, f"{name}-{w}-{j}.npz", stats[j] if original else None, ctx[j]
            )
            p[-1]["selection_increments"] = [evidence[v.uid] for v, _ in g]
            if i == 1:
                p[-1]["scores"] = [v.score for v, _ in g]
            entries.append(p)
            paths[i].append(nodes)
            traces[name].append(t)
        batches.append(entries)
    return w, batches, paths, traces


def snapshot():
    return {
        str(p): digest(p)
        for d in (ROOT, FIXED, PRIOR)
        for p in [d / "base.npz", d / "base-sources.json"]
    }


def run():
    FIXED.mkdir(exist_ok=True, parents=True)
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    maps = json.loads((PRIOR / "maps.json").read_bytes())
    table = {}
    with np.load(ROOT / "sources.npz") as f:
        increments = {
            (k, w): v.tolist()
            for k, w, v in zip(f["ids"], f["words"], f["scores"], strict=True)
        }
    for split, phase in [("fit", "base"), ("lessons", "lessons")]:
        records = json.loads((BEFORE / (split + "-scores.json")).read_bytes())
        entries = json.loads((PRIOR / (phase + "-sources.json")).read_bytes())
        with np.load(
            PRIOR / ("fit.npz" if split == "fit" else "lessons-evidence.npz")
        ) as f:
            ranks = {
                (k, w): v[1]
                for k, w, v in zip(f["ids"], f["words"], f["rank"], strict=True)
            }
        with np.load(PRIOR / (phase + ".npz")) as f:
            contexts, names = f["contexts"], f["words"]
        jobs = [
            (
                w,
                d,
                {k: ranks[k, w] for k in d},
                {k: increments[k, w] for k in d},
                entries[w],
                maps[w]["distinctive"],
                contexts[names == w],
                phase == "base",
            )
            for w, d in sorted(records.items())
        ]
        meshes = [[], []]
        batches = []
        with ProcessPoolExecutor(max_workers=3) as pool:
            for w, rows, paths, trace in pool.map(term, jobs):
                table[w] = trace
                batches.append((w, rows))
                for dest, src in zip(meshes, paths, strict=True):
                    dest.extend(src)
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        for i, folder in enumerate([FIXED, ROOT]):
            save(batches, phase, folder, i)
            np.savez_compressed(
                folder / (phase + "-mesh.npz"),
                words=[w for w, rows in batches for _ in rows],
                nodes=meshes[i],
            )
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(table, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
