"""Reweight three measurements at each material site. No changes to geometry."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material
from contours.fit import MASS, average, register
from distinctive.data import CACHE as SOURCE
from distinctive.data import ROOT as PRIOR
from distinctive.evidence import Bank
from distinctive.evidence import average as affinity
from distinctive.features import appearance
from knowledge.fetch import digest
from provenance.trace import digest as site_digest
from quality.fit import blur, encode
from recurrence.fit import view
from transport.fit import save
from transport.register import warp

from .data import CACHE, FIXED, METHODS, ROOT


@lru_cache(maxsize=1)
def gallery():
    return Bank()


def descriptors(v):
    im = cv2.resize(v.rgb, (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype("f")
    m = cv2.resize((v.sdf > 0).astype("f"), (96, 96), interpolation=cv2.INTER_AREA)
    return appearance(lab, m, (m >= 0.5).astype("uint8"), dense=True)[1]


def contrast(word, sources, queries):
    bank = gallery()
    ids = np.r_[bank.background, bank.idx[word]]
    valid = ~np.isin(bank.ids[ids], sources)
    n = valid[: len(bank.background)].sum()
    reference = bank.y[ids[valid]]
    assert len(reference) > n
    x = reference.reshape(-1, reference.shape[-1])
    scores = (
        (x @ queries.reshape(-1, x.shape[1]).T)
        .reshape(len(reference), reference.shape[1], -1)
        .max(1)
    )
    ratio = (affinity(scores[n:]) - affinity(scores[:n])) / np.maximum(
        0.055, scores[:n].std(0)
    )
    return ratio.clip(-2, 2).reshape(3, 12, 12)


def weights(raw, score):
    # Prevent invalid off-object donors from receiving significant mass.
    x = raw * np.exp(1.65 * score)
    y = 0.12 * MASS[:, None, None] + 0.88 * x / x.sum(0)
    y = np.stack([blur(v, 2.0) for v in y])
    # Record the exact positive blend in unsigned 16-bit coordinates.
    q = np.rint(y * 65535).astype("i4")
    q[0] = 65535 - q[1:].sum(0)
    assert (q > 0).all() and (q <= 65535).all()
    return q.astype("uint16")


def synthesize(views, q):
    w = q.astype("f") / 65535
    x = np.einsum("ihw,ihwc->hwc", w, views)
    low = blur(x, 3.8)
    # Keep contrast where three edge measurements would otherwise cancel.
    local = np.stack([a - blur(a, 3.8) for a in views])
    incoming = (w * (local**2).mean(3)).sum(0)
    residual = x - low
    outgoing = (residual**2).mean(2)
    gain = np.sqrt((blur(incoming, 5) + 16) / (blur(outgoing, 5) + 16)).clip(1.0, 1.60)
    mu = low.mean((0, 1))
    return (mu + 1.10 * (low - mu) + residual * gain[..., None]).clip(0, 255)


def term(item):
    cv2.setNumThreads(1)
    w, poses, meta = item

    @lru_cache(maxsize=32)
    def source(k):
        v = view((k, (w, 0.0)))
        return v, descriptors(v)

    rows = []
    traces = []
    for (state, ctx, ids), row in zip(poses, meta, strict=True):
        sources, flip = row["sources"], row["mirror"]
        group = [(source(k)[0], f) for k, f in zip(sources, flip, strict=True)]
        (images, signed, _), maps = register(group, return_maps=True)
        _, shares = material(images, signed, ids)
        grid = ids.repeat(4, 0).repeat(4, 1)
        coeff = np.column_stack([MASS, shares]).astype("f")[:, grid]
        data = np.stack([source(k)[1] for k in sources])
        field = contrast(w, sources, data)
        scores = np.stack(
            [
                warp(cv2.resize(v[:, :: -1 if f else 1], (192, 192)), m)
                for v, f, m in zip(field, flip, maps, strict=True)
            ]
        )
        valid = 0.065 + 0.935 * np.clip(0.5 + signed / 9, 0, 1)
        prior = valid * coeff
        inside = (state[..., 7] >= 16).repeat(4, 0).repeat(4, 1)
        broad = scores[:, inside].mean(1)[:, None, None]
        variants = [
            weights(prior, p)
            for p in [0.0, np.roll(scores, (96, 96), (1, 2)), broad, scores]
        ]
        if w in gallery().words[:64]:
            name = f"mix-{w}-{len(rows)}.npz"
            with np.load(SOURCE / "maps" / f"distinctive-{w}-{len(rows)}.npz") as f:
                np.testing.assert_allclose(shares, f["shares"])
                np.testing.assert_array_equal(grid[inside], f["labels"])
            values = np.stack([q[:, inside] for q in variants])
            np.savez_compressed(CACHE / name, weights=values)
            traces.append(
                {"file": name, "hash": site_digest(values), "pixels": int(inside.sum())}
            )
        alpha = np.clip(0.5 + average(signed.clip(-13, 13)) / 4, 0, 1)
        variation = np.sqrt(average((images - average(images)) ** 2).mean(2))
        pair = []
        for q in (variants[0], variants[-1]):
            params = encode(synthesize(images, q), alpha, variation)
            np.testing.assert_array_equal(params[..., 7:], state[..., 7:])
            info = {
                **row,
                "min_weight": float(q.min() / 65535),
                "max_weight": float(q.max() / 65535),
            }
            pair.append((params, ctx, ids, info))
        rows.append(tuple(pair))
    return w, rows, traces


def snapshot():
    return {
        str(p): digest(p)
        for p in [
            PRIOR / "base.npz",
            PRIOR / "fit.npz",
            FIXED / "base.npz",
            ROOT / "base.npz",
        ]
    }


def run():
    FIXED.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    traces = {}
    for phase in ["base", "lessons"]:
        entries = json.loads((PRIOR / (phase + "-sources.json")).read_bytes())
        with np.load(PRIOR / (phase + ".npz")) as f:
            bank = {k: f[k] for k in f.files}
        jobs = []
        for w, rows in entries.items():
            keep = bank["words"] == w
            poses = list(
                zip(
                    *(bank[k][keep] for k in ["params", "contexts", "bindings"]),
                    strict=True,
                )
            )
            jobs.append((w, poses, rows))
        batch = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            for w, rows, t in pool.map(term, jobs):
                batch.append((w, rows))
                if t:
                    traces[w] = t
                if len(batch) % 8 == 0:
                    print(phase, len(batch), flush=True)
        for i, folder in enumerate([FIXED, ROOT]):
            save(batch, phase, folder, i)
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")
    (ROOT / "trace.json").write_text(
        json.dumps({"methods": METHODS, "terms": traces}, indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
