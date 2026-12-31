"""Reproduce each subject and cache only the geometric trace, without labels."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from affinity.fit import material, pool
from contours.fit import register, sampling_grid
from contours.generate import draw
from discovery.review import SET
from referents import fixed, generate
from referents.fit import path, view

ROOT = Path("run/provenance")
CACHE = Path("cache/provenance")
MODELS = {"fixed": fixed, "regrouped": generate}


def location(estimate, reflected, grid, inside):
    """Map to a flattened 32 by 32 evaluation grid. Code 1024 denotes off photo."""
    _, _, xy = sampling_grid(estimate)
    lookup = xy[:, ::-1] if reflected else xy
    mapped = cv2.remap(
        lookup, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[inside]
    x, y = np.floor(mapped * 32 / estimate.shape[::-1]).astype(int).T
    valid = (x >= 0) & (x < 32) & (y >= 0) & (y < 32)
    return np.where(valid, 32 * y + x, 1024).astype("uint16")


def digest(*arrays):
    out = hashlib.sha256()
    for v in arrays:
        out.update(v.tobytes())
    return out.hexdigest()


def worker(item):
    cv2.setNumThreads(1)
    word, groups = item
    scores = json.loads((generate.ROOT / "fit-scores.json").read_text())[word]

    @lru_cache(maxsize=32)
    def source(uid):
        return view((uid, (word, scores[uid][0]))), np.load(path(uid, word))

    records = {}
    for key, entries in groups.items():
        modes = MODELS[key].vocabulary(False)[word]
        assert len(entries) == len(modes)
        singles = [draw(word, s, 0, modes)[0] for s in SET["seeds"]]
        pairs = [
            draw(w, s, i, modes)[0]
            for a, _, b, s in SET["pairs"]
            for w, i in [(a, 0), (b, int(b == a))]
            if w == word
        ]
        rows = []
        for j, (entry, (state, context, ids)) in enumerate(
            zip(entries, modes, strict=True)
        ):
            uids = entry["sources"]
            group = [
                (source(uid)[0], mirror)
                for uid, mirror in zip(uids, entry["mirror"], strict=True)
            ]
            aligned, maps = register(group, return_maps=True)
            replay, ctx, regions, metadata = pool(
                group, registration=lambda _, result=aligned: result
            )
            for v, expected in [(replay, state), (ctx, context), (regions, ids)]:
                np.testing.assert_array_equal(v, expected)
            assert metadata["sources"] == uids and metadata["mirror"] == entry["mirror"]
            high = state[..., 7] >= 16
            inside = high.repeat(4, 0).repeat(4, 1)
            assert inside.any() and np.all(ids[high] > 0)
            _, shares = material(aligned[0], aligned[1], ids)
            # Replicate the region weight for every sample within an occupied cell.
            labels = ids.repeat(4, 0).repeat(4, 1)[inside]
            weights = shares[:, labels - 1]
            np.testing.assert_allclose(weights.sum(0), 1, atol=1e-6)
            sites = np.stack(
                [
                    location(source(uid)[1], flip, grid, inside)
                    for uid, flip, grid in zip(uids, entry["mirror"], maps, strict=True)
                ]
            )
            filename = f"{key}-{word}-{j}.npz"
            np.savez_compressed(
                CACHE / filename, sites=sites, labels=labels, shares=shares
            )
            rows.append(
                {
                    "file": filename,
                    "hash": digest(sites, labels, shares),
                    "source_ids": uids,
                    "points": int(inside.sum()),
                    "singles": singles.count(j),
                    "pairs": pairs.count(j),
                }
            )
        records[key] = rows
    return word, records


def main():
    ROOT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    batches = {
        k: json.loads((m.ROOT / "base-sources.json").read_text())
        for k, m in MODELS.items()
    }
    jobs = [
        (w, {k: groups[w] for k, groups in batches.items()})
        for w in sorted(SET["words"])
    ]
    table = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w, records in pool.map(worker, jobs):
            table[w] = records
            if len(table) % 8 == 0:
                print(len(table), flush=True)
    for key in MODELS:
        rows = [r for data in table.values() for r in data[key]]
        assert len(rows) == 379 and sum(r["singles"] for r in rows) == 256
        assert sum(r["pairs"] for r in rows) == 400
        print(key, len(rows), sum(r["points"] for r in rows), flush=True)
    (ROOT / "maps.json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
