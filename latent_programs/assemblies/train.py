"""Pool distinct narrated photographs into quantized spatial modes for sampling."""

import hashlib
import json

import cv2
import numpy as np

from .data import load, vocabulary
from .register import align
from .relations import ROOT, fit, observations


def normal(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-5)


def pool(field, ids, yx, rng, registered):
    # One crop per source and word. Preserve context at the boundary.
    choices = rng.choice(len(ids), min(640, len(ids)), replace=False)
    crop = yx[choices].clip(12, 20)
    y, x = (
        crop[:, None, None] + np.moveaxis(np.indices((24, 24)), 0, 2) - 12
    ).transpose(3, 0, 1, 2)
    images = field[ids[choices, None, None], y, x].astype("f")
    n = len(images)
    modes = []
    groups = []
    v = np.concatenate([images, images[:, :, ::-1]])
    mono = v.mean(-1)
    low = mono.reshape(2 * n, 8, 3, 8, 3).mean((2, 4))
    # Similarity of signed coarse luminance, local edges and relative chroma.
    l = low.reshape(2 * n, -1)
    e = np.concatenate(
        [np.diff(low, axis=axis).reshape(2 * n, -1) for axis in (1, 2)], 1
    )
    chroma = v.mean((1, 2)) - v.mean((1, 2, 3))[:, None]
    feat = np.hstack(
        [normal(l - l.mean(1, keepdims=True)), 0.72 * normal(e), 0.36 * normal(chroma)]
    )
    sim = normal(feat[:n]) @ normal(feat).T
    sim = np.maximum(sim[:, :n], sim[:, n:])
    np.fill_diagonal(sim, -10)
    # Favor spatially consistent, detailed centers over similar uniform backgrounds.
    detail = mono[:n, 4:20, 4:20].std((1, 2))
    outside = np.hstack(
        [mono[:n, 0], mono[:n, -1], mono[:n, :, 0], mono[:n, :, -1]]
    ).std(1)
    salience = 0.18 * np.clip((detail - 0.5 * outside) / 6, -1, 1)
    salience += 0.09 * (
        1 - np.minimum(1, np.linalg.norm(yx[choices] - crop, axis=1) / 8)
    )
    used = np.zeros(n, bool)
    for _ in range(3):
        top = np.argpartition(-sim, 2, axis=1)[:, :3]
        score = np.take_along_axis(sim, top, 1).mean(1) + salience
        j = np.argmax(score - 100 * used)
        group = np.r_[j, top[j]]
        assert len(set(ids[choices[group]])) == 4
        used[group] = True
        sim[:, group] = -10
        flip = feat[group] @ feat[j] < feat[group + n] @ feat[j]
        block = v[group + flip * n]
        # Mean plus a single shared axis of variation. Each draw is
        # supported by four independent observations in equal-size pairs.
        if registered:
            block = align(block)
        mean = block.mean(0)
        axis = (block[:2].mean(0) - block[2:].mean(0)) * 0.5
        modes.append(np.stack([np.rint(mean * 4), np.rint(axis * 4)]).astype(np.int8))
        groups.append(ids[choices[group]])
    return modes, np.array(groups)


def train(registered=False):
    cv2.setNumThreads(1)
    data = load("train")
    field, idx, words, xy, _units = data
    vocab = vocabulary(words)
    d = observations(data, vocab)
    print(len(vocab), len(field), len(d["y"]), flush=True)
    stats = fit(d, len(vocab))
    if not registered:
        np.savez_compressed(ROOT / "relations.npz", words=vocab, **stats)
    order = np.argsort(words, kind="stable")
    labels = words[order]
    modes = []
    counts = []
    rng = np.random.default_rng(234)
    membership = hashlib.sha256()
    for w in vocab:
        sl = order[
            np.searchsorted(labels, w) : np.searchsorted(labels, w, side="right")
        ]
        rows = idx[sl]
        assert len(np.unique(rows)) == len(sl)
        m, g = pool(field, rows, xy[sl], rng, registered)
        modes.append(m)
        counts.append(len(sl))
        membership.update(g.astype("<i4").tobytes())
    np.savez_compressed(
        ROOT / ("aligned.npz" if registered else "modes.npz"),
        words=vocab,
        params=modes,
        counts=counts,
    )
    meta = {
        "terms": len(vocab),
        "photos": len(field),
        "events": len(idx),
        "interior": len(d["y"]),
        "pooled_sources_digest": membership.hexdigest(),
    }
    if registered:
        assert meta == json.loads((ROOT / "training.json").read_text())
    else:
        (ROOT / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    train("--aligned" in sys.argv)
