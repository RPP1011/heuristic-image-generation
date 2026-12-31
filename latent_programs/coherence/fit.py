"""Compare ownership on fixed triples and grouping. Seal source maps at fit time."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material, pool
from contours.fit import register
from contours.fit import view as observe
from contours.generate import draw
from discovery.review import SET
from knowledge.fetch import digest
from provenance.trace import digest as mapping_digest
from provenance.trace import location
from recurrence.data import ROOT as PRIOR
from recurrence.propose import support
from referents.fit import candidates
from transport.detail import study
from transport.fit import save

from .data import CACHE, FIXED, ROOT
from .groups import group
from .propose import path

METHODS = ["previous", "ownership", "joint"]


def view(record):
    return observe(record, lambda im, e: np.load(path(record[0], e[0])))


def record(group, mask, stem, draws, prior, *, cache=CACHE, capture=None):
    aligned, maps = register(group, return_maps=True)
    if capture is not None:
        capture(maps)
    shares = []

    def surface(x, s, ids):
        image, weights = material(x, s, ids)
        shares.append(weights)
        return image, weights

    fit = pool(group, lambda _: aligned, surface=surface)
    state, _context, ids, row = fit
    if prior is not None:
        for previous, actual in zip(prior, fit[:3], strict=True):
            np.testing.assert_array_equal(previous, actual)
    assert row["min_weight"] > 0 and len(set(row["sources"])) == 3
    inside = (state[..., 7] >= 16).repeat(4, 0).repeat(4, 1)
    inner = (
        cv2.erode(
            inside.astype("uint8"),
            np.ones((9, 9), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    detail = None
    if inner.any():
        raw = np.stack([v.rgb[:, :: -1 if flip else 1] for v, flip in group])
        detail = np.stack([study(x, inner) for x in [raw, aligned[0]]]).tolist()
    stats = {"pixels": int(inside.sum()), "inner": int(inner.sum()), "detail": detail}
    if draws is not None:
        sites = np.stack(
            [
                location(mask(v.uid), flip, grid, inside)
                for (v, flip), grid in zip(group, maps, strict=True)
            ]
        )
        labels = ids.repeat(4, 0).repeat(4, 1)[inside]
        weights = shares[0]
        assert labels.min() > 0
        np.testing.assert_allclose(weights.sum(0), 1, atol=1e-6)
        filename = stem + ".npz"
        np.savez_compressed(
            cache / "maps" / filename, sites=sites, labels=labels, shares=weights
        )
        stats.update(
            file=filename,
            hash=mapping_digest(sites, labels, weights),
            source_ids=row["sources"],
            singles=draws[0],
            pairs=draws[1],
        )
    return fit, stats


def term(item):
    cv2.setNumThreads(1)
    w, records, entries, previous, original = item

    @lru_cache(maxsize=128)
    def mask(uid, old=False):
        return np.load((support if old else path)(uid, w))

    @lru_cache(maxsize=128)
    def source(uid, old=False):
        p, repeat, contrast, gap, structure = records[uid]
        v = observe((uid, (w, p)), lambda *_: mask(uid, old))
        v.score += float(
            -0.39 * p
            + 2.25 * repeat
            + 1.32 * contrast
            - 0.58 * gap
            + 1.7 * np.clip(structure, -0.8, 0.8)
        )
        return v

    singles = [draw(w, s, 0, entries)[0] for s in SET["seeds"]]
    pairs = [
        draw(w, s, i, entries)[0]
        for a, _, b, s in SET["pairs"]
        for word, i in [(a, 0), (b, int(a == b))]
        if word == w
    ]
    samples = [source(k) for k in candidates(records)]
    assert len(entries) == min(6, len(samples))
    observations = {k: [] for k in METHODS}
    batch = []
    for j, (entry, (replaced, cost)) in enumerate(
        zip(entries, group(samples, len(entries)), strict=True)
    ):
        fits = []
        draws = (singles.count(j), pairs.count(j)) if original else None
        for i, method in enumerate(METHODS):
            g = (
                replaced
                if i == 2
                else [
                    (source(k, i == 0), mirror)
                    for k, mirror in zip(entry["sources"], entry["mirror"], strict=True)
                ]
            )
            fit, stats = record(
                g,
                lambda k, old=i == 0: mask(k, old),
                f"{method}-{w}-{j}",
                draws,
                previous[j] if i == 0 else None,
            )
            if i == 2:
                fit[-1]["cost"] = cost
            if i:
                fits.append(fit)
            observations[method].append(stats)
        batch.append(tuple(fits))
    return w, batch, observations


def snapshot():
    return {
        str(p): digest(p)
        for p in [
            ROOT / "weights.json",
            PRIOR / "weights.json",
            FIXED / "base.npz",
            ROOT / "base.npz",
        ]
    }


def run():
    FIXED.mkdir(exist_ok=True)
    (CACHE / "maps").mkdir(exist_ok=True)
    stats = {}
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        records = json.loads((PRIOR / (phase + "-scores.json")).read_bytes())
        entries = json.loads((PRIOR / (name + "-sources.json")).read_bytes())
        with np.load(PRIOR / (name + ".npz")) as f:
            bank = {key: f[key] for key in f.files}
        jobs = []
        for w, rows in sorted(entries.items()):
            keep = bank["words"] == w
            previous = list(
                zip(
                    *(bank[k][keep] for k in ["params", "contexts", "bindings"]),
                    strict=True,
                )
            )
            assert len(previous) == len(rows)
            if name == "lessons":
                assert len(records[w]) == 8 and set(records[w]) == set(
                    SET["lessons"][w]
                )
            jobs.append((w, records[w], rows, previous, name == "base"))
        batches = []
        with ProcessPoolExecutor(max_workers=3) as workers:
            for w, pairs, info in workers.map(term, jobs):
                batches.append((w, pairs))
                stats[w] = info
                if len(batches) % 8 == 0:
                    print(name, len(batches), flush=True)
        for j, folder in enumerate((FIXED, ROOT)):
            save(batches, name, folder, j)
        if name == "base":
            before = snapshot()
    assert snapshot() == before
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "maps.json").write_text(json.dumps(stats, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
