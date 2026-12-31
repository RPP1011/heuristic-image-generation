"""Re-estimate pose geometry from frozen contours and reproject occupied sites."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from affinity.fit import regions
from claims.data import ROOT as OLD
from claims.fit import encode
from claims.propose import proposal, removed
from consensus.fusion import Q, fuse, geometry, silhouette
from contours.fit import average, view
from harmonics.measure import hashes
from knowledge.fetch import digest
from provenance.trace import digest as fingerprint
from provenance.trace import location

from .data import MODES, ROOT, unpack


def estimate(views, masks, start):
    order = [start] + [j for j in range(3) if j != start]
    g = [views[j] for j in order]
    (aligned, signed, _), maps, nodes, _ = geometry(g)
    alpha = silhouette(signed)
    ids = regions(aligned, alpha)
    image, q = fuse(aligned)
    variation = np.sqrt(average((aligned - average(aligned)) ** 2).mean(2))
    params = encode(image, alpha, variation)
    assert np.array_equal(ids > 0, params[..., 7] > 0)
    inside = (params[..., 7] >= 16).repeat(4, 0).repeat(4, 1)
    assert inside.any()
    flat = location(masks[start], g[0][1], maps[0], np.ones_like(inside, bool))
    sites = np.stack(
        [np.bincount(arr, minlength=1025) for arr in (flat[inside.ravel()], flat)]
    ).astype("i4")
    weights = q[:, :, inside]
    assert np.all(weights.sum(1) == Q) and weights.min() > 0
    raw = np.stack([v.rgb[:, :: -1 if flip else 1] for v, flip in g])

    def mae(values):
        return np.abs(values.astype(float) - image)[:, inside].mean((1, 2)).tolist()

    trace = {
        "order": order,
        "sources": [v.uid for v, _ in g],
        "regions": int(ids.max()),
        "pixels": int(inside.sum()),
        "bands": fingerprint(weights),
        "mesh": fingerprint(nodes),
        "weight_range": [float(weights.min() / Q), float(weights.max() / Q)],
        "raw": mae(raw),
        "registered": mae(aligned),
    }
    return params, ids, sites, trace, nodes


def term(item):
    cv2.setNumThreads(1)
    w, rows, bits = item
    results = []
    for r in rows:
        items = []
        for k in (0, 1, 3):
            group = []
            masks = []
            for uid, flip, f in zip(
                r["sources"], r["mirror"], r["frames"], strict=True
            ):
                mask = (
                    proposal(uid, w)
                    if not k
                    else cv2.GaussianBlur(unpack(bits, f, k), (3, 3), 0.49)
                )
                v = view((uid, (w, 0.0)), lambda *_, mask=mask: mask)
                group.append((v, flip))
                masks.append(mask)
            items.append(estimate(group, masks, 0))
        items.append(estimate(group, masks, r["leader"]) if r["leader"] else items[-1])
        results.append(items)
    return w, results


def snapshot():
    return {**hashes(), **{str(p): digest(p) for p in ROOT.rglob("base*.npz")}}


def stage(phase):
    groups = json.loads((ROOT / (phase + "-queries.json")).read_text())
    with np.load(ROOT / (phase + "-masks.npz")) as z:
        bits = z["values"]
    data = []
    words = []
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [(w, g, bits) for w, g in sorted(groups.items())]
        for w, rows in pool.map(term, jobs):
            words.extend([w] * len(rows))
            data.extend(rows)
            print(phase, w, len(data), flush=True)
    with np.load(OLD / (phase + ".npz")) as z:
        assert np.array_equal(z["words"], words)
        for i, key in enumerate(["params", "bindings"]):
            np.testing.assert_array_equal(z[key], np.stack([p[0][i] for p in data]))
    for k, path in enumerate([ROOT / "local", ROOT / "aligned", ROOT], 1):
        path.mkdir(exist_ok=True)
        np.savez_compressed(
            path / (phase + ".npz"),
            words=words,
            params=[p[k][0] for p in data],
            bindings=[p[k][1] for p in data],
        )
    np.savez_compressed(
        ROOT / (phase + "-sites.npz"),
        words=words,
        modes=MODES,
        sites=[[v[2] for v in p] for p in data],
        nodes=[[v[4] for v in p] for p in data],
    )
    (ROOT / (phase + "-traces.json")).write_text(
        json.dumps([[v[3] for v in p] for p in data], separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    removed()
    stage("base")
    before = snapshot()
    stage("lessons")
    assert snapshot() == before
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
