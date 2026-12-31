"""Change the estimated extents alone and record exactly where each sample came from."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from coherence.fit import record
from contours.fit import XY
from contours.fit import view as observe
from distinctive.data import ROOT as PRIOR
from elastic.fit import constrain
from knowledge.fetch import digest
from recurrence.propose import support
from transport.fit import save

from .data import CACHE, FIXED, ROOT
from .propose import mask

GROUPS = ["previous", "all", "conditioned"]


def view(item, *, variant):
    uid, (w, _) = item
    return observe(item, lambda *_: mask(uid, w, variant))


def term(item):
    cv2.setNumThreads(1)
    w, entries, draws, previous = item

    @lru_cache(maxsize=56)
    def seed(uid, i):
        return np.load(support(uid, w)) if i == 0 else mask(uid, w, i - 1)

    @lru_cache(maxsize=56)
    def get(uid, i):
        return observe((uid, (w, 0.0)), lambda *_: seed(uid, i))

    traces = {k: [] for k in GROUPS}
    result = []
    meshes = []
    for j, (entry, trace) in enumerate(zip(entries, draws, strict=True)):
        fits = []
        nodes = []
        for i, method in enumerate(GROUPS):
            group = [
                (get(k, i), f)
                for k, f in zip(entry["sources"], entry["mirror"], strict=True)
            ]

            def capture(maps, nodes=nodes):
                field, _ = constrain(maps - XY)
                nodes.append(field)

            fitted, row = record(
                group,
                lambda uid, i=i: seed(uid, i),
                f"{method}-{w}-{j}",
                (trace["singles"], trace["pairs"]) if "singles" in trace else None,
                None if i else previous[j],
                cache=CACHE,
                capture=capture if i else None,
            )
            assert all(fitted[-1][k] == entry[k] for k in ("sources", "mirror"))
            if i:
                fits.append(fitted)
            elif "hash" in trace:
                assert row["hash"] == trace["hash"]
            traces[method].append(row)
        result.append(fits)
        meshes.append(nodes)
    return w, result, traces, meshes


def snapshot():
    return {
        str(p): digest(p)
        for p in [
            PRIOR / "base.npz",
            FIXED / "base.npz",
            ROOT / "base.npz",
            FIXED / "base-mesh.npz",
            ROOT / "base-mesh.npz",
        ]
    }


def run():
    (CACHE / "maps").mkdir(exist_ok=True, parents=True)
    FIXED.mkdir(exist_ok=True, parents=True)
    info = json.loads((PRIOR / "maps.json").read_bytes())
    output = {}
    for phase in ("base", "lessons"):
        meta = json.loads((PRIOR / (phase + "-sources.json")).read_bytes())
        with np.load(PRIOR / (phase + ".npz")) as f:
            names = f["words"]
            bank = [f[k] for k in ("params", "contexts", "bindings")]
        jobs = []
        for w, entries in meta.items():
            previous = list(zip(*(x[names == w] for x in bank), strict=True))
            jobs.append((w, entries, info[w]["distinctive"], previous))
        batches = []
        codes = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            for w, models, trace, meshes in pool.map(term, jobs):
                batches.append((w, models))
                codes.extend(meshes)
                output[w] = trace
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        np.testing.assert_array_equal(names, [w for w, v in batches for _ in v])
        for i, folder in enumerate([FIXED, ROOT]):
            save(batches, phase, folder, i)
            np.savez_compressed(
                folder / (phase + "-mesh.npz"), words=names, nodes=np.stack(codes)[:, i]
            )
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
