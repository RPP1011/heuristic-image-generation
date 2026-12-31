"""Refit the original image triples with signed changes only at their edges."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from coherence.fit import record
from contours.fit import XY
from contours.fit import view as observe
from contrastive.data import CACHE
from contrastive.data import ROOT as PRIOR
from elastic.fit import constrain
from knowledge.fetch import digest
from transport.fit import save

from .data import ROOT
from .propose import changes, mask


def view(item):
    uid, (w, _) = item
    return observe(item, lambda *_: mask(uid, w))


def term(item):
    cv2.setNumThreads(1)
    w, entries, prior = item

    @lru_cache(maxsize=24)
    def support(uid):
        return mask(uid, w)

    @lru_cache(maxsize=24)
    def source(uid):
        return observe((uid, (w, 0)), lambda *_: support(uid))

    rows = []
    meshes = []
    traces = []
    for j, (entry, trace) in enumerate(zip(entries, prior, strict=True)):

        def capture(maps):
            meshes.append(constrain(maps - XY)[0])

        group = [
            (source(uid), flip)
            for uid, flip in zip(entry["sources"], entry["mirror"], strict=True)
        ]
        counts = (trace["singles"], trace["pairs"]) if "singles" in trace else None
        result, info = record(
            group,
            support,
            f"edge-{w}-{j}",
            counts,
            None,
            cache=CACHE,
            capture=capture,
        )
        result[-1]["boundary_edits"] = [
            [int((changes()[k, w] > 0).sum()), int((changes()[k, w] < 0).sum())]
            for k in entry["sources"]
        ]
        rows.append([result])
        traces.append(info)
    return w, rows, meshes, traces


def snapshot():
    return {
        str(p): digest(p)
        for p in [ROOT / "base.npz", ROOT / "base-mesh.npz", PRIOR / "base.npz"]
    }


def run():
    (CACHE / "maps").mkdir(parents=True, exist_ok=True)
    maps = json.loads((PRIOR / "maps.json").read_bytes())
    for d in maps.values():
        d.pop("all")
    for phase in ("base", "lessons"):
        meta = json.loads((PRIOR / (phase + "-sources.json")).read_bytes())
        batches = []
        nodes = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            for w, rows, fields, out in pool.map(
                term, [(w, v, maps[w]["previous"]) for w, v in meta.items()]
            ):
                batches.append((w, rows))
                nodes.extend(fields)
                maps[w]["word"] = out
                if len(batches) % 8 == 0:
                    print(phase, len(batches), flush=True)
        save(batches, phase, ROOT, 0)
        np.savez_compressed(
            ROOT / (phase + "-mesh.npz"),
            words=[w for w, r in batches for _ in r],
            nodes=nodes,
        )
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
