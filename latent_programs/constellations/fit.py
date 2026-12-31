"""Keep every prior subject triple. Estimate registration and bindings once per pose."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import cv2
import numpy as np

from affinity.fit import pool
from contours.fit import average
from knowledge.fetch import digest
from quality.fit import encode
from recurrence.data import ROOT as PRIOR
from recurrence.fit import view
from transport.data import ROOT as WEIGHTS
from transport.register import bind

from .data import ALIGNED, ROOT
from .material import mix
from .register import match


def pose(group):
    aligned, moves, confidence, meta = match(group)
    first = pool(
        group,
        lambda _: aligned,
        binding=partial(bind, moves=moves, confidence=confidence),
    )
    views, signed, _ = aligned
    assert views.dtype == np.float32
    distance = average(signed.clip(-13, 13))
    alpha = np.clip(0.5 + distance / 4, 0, 1)
    params, ctx, ids, row = first
    image, shares = mix(views, signed, ids, confidence)
    variation = np.sqrt(average((views - average(views)) ** 2).mean(2))
    updated = encode(image, alpha, variation)
    assert np.array_equal(updated[..., 7:], params[..., 7:])
    assert np.isfinite(image).all() and min(row["min_weight"], shares.min()) > 0
    row.update(
        **meta,
        confidence=confidence[1:].mean((1, 2)).tolist(),
        shift=float(np.linalg.norm(moves, axis=3).mean()),
    )
    audit = {
        **row,
        "min_weight": float(shares.min()),
        "max_weight": float(shares.max()),
    }
    return first, (updated, ctx, ids, audit)


def term(item):
    cv2.setNumThreads(1)
    w, sources = item

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, (w, 0.0)))

    examples = []
    for row in sources:
        group = [
            (get(uid), flip)
            for uid, flip in zip(row["sources"], row["mirror"], strict=True)
        ]
        pair = pose(group)
        assert all(pair[0][-1][k] == row[k] for k in ("sources", "mirror"))
        examples.append(pair)
    return w, examples


def save(batches, name, folder, index):
    words, states, contexts, bindings = [], [], [], []
    traces = {}
    for w, pairs in batches:
        traces[w] = []
        for pair in pairs:
            s, c, b, row = pair[index]
            words.append(w)
            states.append(s)
            contexts.append(c)
            bindings.append(b)
            traces[w].append(row)
    np.savez_compressed(
        folder / (name + ".npz"),
        words=words,
        params=states,
        contexts=contexts,
        bindings=bindings,
    )
    (folder / (name + "-sources.json")).write_text(json.dumps(traces, indent=1) + "\n")


def snapshot():
    return {
        str(p): digest(p)
        for p in (
            WEIGHTS / "weights.json",
            PRIOR / "weights.json",
            ALIGNED / "base.npz",
            ROOT / "base.npz",
        )
    }


def run():
    ALIGNED.mkdir(exist_ok=True)
    for name in ("base", "lessons"):
        subjects = json.loads((PRIOR / (name + "-sources.json")).read_bytes())
        batch = []
        with ProcessPoolExecutor(max_workers=3) as workers:
            for k, res in enumerate(workers.map(term, sorted(subjects.items())), 1):
                batch.append(res)
                if k % 8 == 0:
                    print(name, k, flush=True)
        for j, path in enumerate((ALIGNED, ROOT)):
            save(batch, name, path, j)
        if name == "base":
            before = snapshot()
    assert snapshot() == before
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")


if __name__ == "__main__":
    run()
