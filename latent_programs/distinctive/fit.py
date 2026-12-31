"""Re-score the earlier proposals before grouping. Seal each contribution."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from coherence.fit import record
from contours.generate import draw
from discovery.review import SET
from knowledge.fetch import digest
from recurrence.data import ROOT as PRIOR
from recurrence.fit import group, view
from recurrence.propose import support
from referents.fit import candidates
from transport.fit import save

from .data import CACHE, FIXED, ROOT

METHODS = ["previous", "generic", "distinctive"]


def term(item):
    cv2.setNumThreads(1)
    w, records, entries, previous, original, ranks = item

    @lru_cache(maxsize=96)
    def mask(uid):
        return np.load(support(uid, w))

    @lru_cache(maxsize=96)
    def source(uid):
        p, repeat, contrast, gap, structure = records[uid]
        v = view((uid, (w, p)))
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
        for name, i in [(a, 0), (b, int(a == b))]
        if name == w
    ]
    samples = [source(k) for k in candidates(records)]
    assert len(entries) == min(6, len(samples))
    variants = []
    for m in range(2):
        # Bound the influence of the new term. Every observation remains
        # eligible, including thin masks that vanished at the audit resolution.
        adjusted = [
            replace(
                v,
                score=float(
                    0.68 * v.score + 1.35 * np.clip(ranks[v.uid][m], -2.5, 2.5)
                ),
            )
            for v in samples
        ]
        variants.append(list(group(adjusted)))
    observations = {k: [] for k in METHODS}
    batch = []
    for j, entry in enumerate(entries):
        fits = []
        draws = (singles.count(j), pairs.count(j)) if original else None
        initial = [
            (source(k), mirror)
            for k, mirror in zip(entry["sources"], entry["mirror"], strict=True)
        ]
        for i, (method, chosen) in enumerate(
            zip(METHODS, [initial, variants[0][j], variants[1][j]], strict=True)
        ):
            fit, stats = record(
                chosen,
                mask,
                f"{method}-{w}-{j}",
                draws,
                previous[j] if i == 0 else None,
                cache=CACHE,
            )
            if i:
                fit[-1]["priority"] = [v.score for v, _ in chosen]
                fit[-1]["evidence"] = [ranks[v.uid] for v, _ in chosen]
                fits.append(fit)
            observations[method].append(stats)
        batch.append(tuple(fits))
    return w, batch, observations


def snapshot():
    return {
        str(p): digest(p)
        for p in [
            ROOT / "fit.npz",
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
        ranks = {w: {} for w in entries}
        with np.load(
            ROOT / (("lessons-evidence" if phase == "lessons" else phase) + ".npz")
        ) as f:
            for w, k, pair in zip(f["words"], f["ids"], f["rank"], strict=True):
                ranks[w][k] = pair.tolist()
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
            assert set(ranks[w]) == set(records[w])
            jobs.append((w, records[w], rows, previous, name == "base", ranks[w]))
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
