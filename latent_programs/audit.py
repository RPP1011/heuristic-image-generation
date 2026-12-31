"""Audit a discrete codec with source-held-out images. Does not modify the dictionary."""

import json
from pathlib import Path

import numpy as np

from codec import dct, detail, encode, heldout, render, rgb, unpack
from program import features, recolor


def cosine(x, base):
    # 105 pairs * 6^2 amplitudes + 15 singles * 20 amplitudes + 1 flat = 4081 entries.
    basis = dct()
    coef = detail(x) @ basis.T / 16
    idx = np.abs(coef).argsort(-1)[..., -2:]
    a = np.take_along_axis(coef, idx, -1)
    levels = np.array([-44, -15, -4, 4, 15, 44], np.float32)
    q = levels[np.abs(a[..., None] - levels).argmin(-1)]
    one = np.array([2, 4, 7, 11, 16, 23, 32, 45, 62, 87], np.float32)
    single = np.zeros_like(q)
    single[..., 1] = (
        np.sign(a[..., 1]) * one[np.abs(np.abs(a[..., 1:]) - one).argmin(-1)]
    )
    q = np.where(
        ((single - a) ** 2).sum(-1, keepdims=True)
        < ((q - a) ** 2).sum(-1, keepdims=True),
        single,
        q,
    )
    q *= ((q - a) ** 2).sum(-1, keepdims=True) < (a * a).sum(-1, keepdims=True)
    return np.clip(
        base + unpack((basis[idx] * q[..., None]).sum(-2))[..., None], 0, 255
    )


def audit():
    book = np.load("run/book.npy")
    h = np.zeros((256, 128), int)
    seen = changed = spill = 0
    errors = []
    for path in sorted(Path("cache").glob("coco*.npz")):
        with np.load(path) as f:
            x = f["x"][heldout(f["id"])][:16]
        code = encode(x, book)
        base = rgb(code[..., :3])
        compare = cosine(x, base.repeat(4, 1).repeat(4, 2))
        errors.append(float(((x - compare) ** 2).mean()))
        ctx, _ = features(base)
        active = code[..., 4] > 0
        np.add.at(h, (code[..., 3][active], ctx[active]), 1)
        mask = np.zeros(active.shape, bool)
        mask[:, 10:22, 10:22] = True
        before = render(code, book)
        after = render(recolor(code, mask, [40, -24, 8]), book)
        region = mask.repeat(4, 1).repeat(4, 2)
        moved = (before != after).any(-1)
        changed += int((moved & region).sum())
        spill += int((moved & ~region).sum())
        seen += len(x)
    p = h / np.maximum(h.sum(1, keepdims=True), 1)
    effective = np.exp(-(p * np.log(np.maximum(p, 1e-12))).sum(1))
    r = {
        "images": seen,
        "cosine_adaptive_db": float(10 * np.log10(255**2 / np.mean(errors))),
        "intervention_changed_pixels": changed,
        "intervention_outside_pixels": spill,
        "median_effective_contexts": float(np.median(effective)),
        "min_uses": int(h.sum(1).min()),
        "uses": h.sum(1).tolist(),
        "dominant_context": h.argmax(1).tolist(),
    }
    Path("run/audit.json").write_text(json.dumps(r, indent=2) + "\n")
    print({k: v for k, v in r.items() if not isinstance(v, list)})


if __name__ == "__main__":
    audit()
