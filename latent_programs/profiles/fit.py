"""Refit every subject using the same input triples, changing only the foreground."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material, regions
from contours.fit import average, register
from knowledge.fetch import digest
from quality.fit import XY, encode
from recurrence.data import ROOT as PRIOR
from recurrence.fit import view
from recurrence.propose import support
from transport.fit import save

from .data import ROOT, SHAPE
from .material import surface
from .model import MARGIN, N, forecast, normalize, reflect


def boundary(signed, probability):
    distance = average(signed.clip(-13, 13))
    x, y, w, h = cv2.boundingRect((distance >= 0).astype("uint8"))
    step = N / (MARGIN * max(w, h))
    xy = (XY - np.float32([x + (w - 1) / 2, y + (h - 1) / 2])) * step + (N - 1) / 2
    expected = cv2.remap(probability, xy, None, cv2.INTER_LINEAR)
    # Use the forecast only within a narrow transition. Withhold the
    # correction where all three agree. Limit it on very small poses.
    occ = np.clip(0.5 + signed / 8, 0, 1)
    disagreement = occ.max(0) - occ.min(0)
    correction = (
        np.clip(2 * expected - 1, -1, 1) * min(6.5, 0.055 * max(w, h)) * disagreement
    )
    distance += np.maximum(0, 1 - abs(distance) / 10) * correction
    if distance.max() < 0:
        raise ValueError("empty pose")
    return np.clip(0.5 + distance / 4, 0, 1)


def pose(group, prior, context, row):
    views, signed, _ = register(group)
    alpha = boundary(signed, prior)
    # Penalize inconsistency of coverage across boundaries between cells.
    valid = (
        np.clip(0.5 + signed / 8, 0, 1)
        .reshape(3, N, 4, N, 4)
        .mean((2, 4))
        .reshape(3, -1)
    )

    def cost(i, j):
        return 1.35 * abs(valid[:, i] - valid[:, j]).mean(0)

    ids = regions(views, alpha, boundary=cost)
    variation = np.sqrt(average((views - average(views)) ** 2).mean(2))
    states = []
    for fn in (material, surface):
        image, shares = fn(views, signed, ids)
        assert np.isfinite(image).all() and shares.min() > 0
        params = encode(image, alpha, variation)
        assert np.array_equal(ids > 0, params[..., 7] > 0)
        audit = {
            **row,
            "regions": int(ids.max()),
            "area": float(alpha.mean()),
            "min_weight": float(shares.min()),
            "max_weight": float(shares.max()),
        }
        states.append((params, context, ids, audit))
    assert np.array_equal(states[0][0][..., 7:], states[1][0][..., 7:])
    return tuple(states)


def term(item):
    cv2.setNumThreads(1)
    w, rows, contexts = item

    @lru_cache(maxsize=24)
    def read(uid):
        return view((uid, (w, 0.0))), reflect(normalize(np.load(support(uid, w))))

    batch = []
    fields = []
    for row, context in zip(rows, contexts, strict=True):
        ids = row["sources"]
        assert len(set(ids)) == 3
        group = [
            (read(k)[0], mirror) for k, mirror in zip(ids, row["mirror"], strict=True)
        ]
        triple = np.stack([read(k)[1] for k in ids])
        prob = forecast(triple)
        fields.append([triple.mean(0), prob])
        batch.append(pose(group, prob, context, row))
    return w, batch, fields


def snapshot():
    return {
        str(p): digest(p)
        for p in [
            ROOT / "weights.json",
            PRIOR / "weights.json",
            SHAPE / "base.npz",
            ROOT / "base.npz",
            ROOT / "base-fields.npz",
        ]
    }


def run():
    SHAPE.mkdir(exist_ok=True, parents=True)
    for name in ("base", "lessons"):
        source = json.loads((PRIOR / (name + "-sources.json")).read_bytes())
        if name == "lessons":
            spec = json.loads((PRIOR.parent / "discovery/challenge.json").read_bytes())[
                "lessons"
            ]
            assert set(spec) == set(source)
            for w, rows in source.items():
                assert len(spec[w]) == 8
                assert all(set(r["sources"]) <= set(spec[w]) for r in rows)
        with np.load(PRIOR / (name + ".npz")) as f:
            names = f["words"]
            contexts = f["contexts"]
        inputs = [(w, rows, contexts[names == w]) for w, rows in sorted(source.items())]
        batch = []
        values = []
        with ProcessPoolExecutor(max_workers=3) as workers:
            for w, pairs, fields in workers.map(term, inputs):
                batch.append((w, pairs))
                values.extend(fields)
                if len(batch) % 8 == 0:
                    print(name, len(batch), flush=True)
        assert names.tolist() == [w for w, pairs in batch for _ in pairs]
        np.savez_compressed(
            ROOT / (name + "-fields.npz"),
            words=names,
            fields=np.rint(65535 * np.stack(values)).clip(0, 65535).astype("uint16"),
        )
        for j, folder in enumerate((SHAPE, ROOT)):
            save(batch, name, folder, j)
        if name == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")


if __name__ == "__main__":
    run()
