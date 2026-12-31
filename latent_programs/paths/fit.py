"""Compute new pose weights and seal registration traces before any label joins."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import regions
from consensus.data import ROOT as OLD
from consensus.fusion import Q, fuse, silhouette, triangles
from consensus.weights import shared
from contours.fit import XY, average
from discovery.learn import quantize
from elastic.fit import align
from knowledge.fetch import digest
from provenance.trace import digest as fingerprint
from provenance.trace import location
from recurrence.fit import view
from recurrence.propose import support
from transport.detail import study
from transport.fit import save

from .align import measure
from .data import CACHE, LOCAL, ROOT


def encode(image, alpha, aligned):
    bank, zeros = shared()
    p = quantize(image, alpha, zeros, bank.reshape(64, 16))
    std = np.sqrt(average((aligned - average(aligned)) ** 2).mean(2))
    variation = (
        np.rint(std.reshape(48, 4, 48, 4).mean((1, 3)) / 3).clip(0, 31).astype("i1")
    )
    return np.concatenate([p, variation[..., None]], axis=2)


def pose(group, w, k, ctx, counts, base):
    order, moves, nodes, data = measure(group)
    g = [group[j] for j in order]
    aligned, signed, _ = align(g, moves, None)
    alpha = silhouette(signed)
    ids = regions(aligned, alpha)
    image, weights = fuse(aligned)
    p = encode(image, alpha, aligned)
    inside = (p[..., 7] >= 16).repeat(4, 0).repeat(4, 1)
    assert inside.any() and np.array_equal(ids > 0, p[..., 7] > 0)
    inner = (
        cv2.erode(
            inside.astype("u1"),
            np.ones((9, 9), "u1"),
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
    maps = XY + moves
    area = triangles(maps)
    assert area.min() > 0
    coeff = weights[:, :, inside]
    assert (coeff.sum(1) == Q).all()
    row = {
        "sources": [v.uid for v, _ in g],
        "mirror": [flip for _, flip in g],
        "regions": int(ids.max()),
        "min_triangle": float(area.min()),
        "area": float(alpha.mean()),
        "band_means": (coeff.mean(-1) / Q).tolist(),
        "min_weight": float(coeff.min() / Q),
        "max_weight": float(coeff.max() / Q),
        **data,
    }
    trace = {
        "pixels": int(inside.sum()),
        "inner": int(inner.sum()),
        "detail": detail,
        "mesh_hash": fingerprint(nodes),
        "bands": fingerprint(coeff),
    }
    if base:
        sites = np.stack(
            [
                location(np.load(support(v.uid, w)), flip, grid, inside)
                for (v, flip), grid in zip(g, maps, strict=True)
            ]
        )
        file = f"{w}-{k}.npz"
        np.savez_compressed(CACHE / "maps" / file, sites=sites, coeff=coeff)
        trace.update(
            file=file,
            hash=fingerprint(sites, coeff),
            source_ids=row["sources"],
            singles=counts["singles"],
            pairs=counts["pairs"],
        )
    return (p, ctx, ids, row), nodes, trace


def term(job):
    cv2.setNumThreads(1)
    w, meta, contexts, old, base = job

    @lru_cache
    def raw(uid):
        return view((uid, (w, 0.0)))

    records = []
    for j, (t, ctx, count) in enumerate(zip(meta, contexts, old, strict=True)):
        g = [(raw(k), flip) for k, flip in zip(t["sources"], t["mirror"], strict=True)]
        records.append(pose(g, w, j, ctx, count, base))
    return w, records


def snapshot():
    return {
        str(p): digest(p)
        for folder in [OLD, LOCAL, ROOT]
        for p in (folder / "base.npz", folder / "base-sources.json")
    }


def local(phase):
    with (
        np.load(OLD / (phase + ".npz")) as f,
        np.load(OLD / "without-votes.npz") as changes,
    ):
        data = dict(f)
        for w in np.unique(data["words"]):
            idx = data["words"] == w
            state = data["params"][idx]
            state[..., [0, 4, 5, 6]] = changes[w]
            data["params"][idx] = state
    np.savez_compressed(LOCAL / (phase + ".npz"), **data)
    path = phase + "-sources.json"
    (LOCAL / path).write_bytes((OLD / path).read_bytes())


def run():
    LOCAL.mkdir(exist_ok=True, parents=True)
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    prev = json.loads((OLD / "maps.json").read_bytes())
    maps = {}
    for phase in ["base", "lessons"]:
        local(phase)
        meta = json.loads((OLD / (phase + "-sources.json")).read_bytes())
        with np.load(OLD / (phase + ".npz")) as f:
            ctx, names = f["contexts"], f["words"]
        jobs = [
            (w, meta[w], ctx[names == w], prev[w]["isolated"], phase == "base")
            for w in sorted(meta)
        ]
        batches = []
        words = []
        nodes = []
        with ProcessPoolExecutor(3) as pool:
            for w, records in pool.map(term, jobs):
                maps[w] = {
                    "previous": prev[w]["isolated"],
                    "local": prev[w]["isolated"],
                    "paths": [r[2] for r in records],
                }
                batches.append((w, [(r[0],) for r in records]))
                words.extend([w] * len(records))
                nodes.extend(r[1] for r in records)
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        save(batches, phase, ROOT, 0)
        np.savez_compressed(ROOT / (phase + "-mesh.npz"), words=words, nodes=nodes)
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
