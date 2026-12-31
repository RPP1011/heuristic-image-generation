"""Register broad context boundaries and pool color and exterior texture."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from knowledge.fetch import digest
from quality.data import CACHE as PHOTOS
from quality.data import targets
from referents.fit import path
from referents.generate import ROOT as OLD

from .data import ROOT
from .haar import LEVELS, split

MASS = np.float32([0.43, 0.32, 0.25])


def resize(a, n):
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def boundary(color, exterior):
    # Look for a broad transition supported along many columns. Use
    # vertical derivative magnitude so the two sides can have either sign.
    field = cv2.GaussianBlur(color, (0, 0), 1.3)
    grad = np.linalg.norm(field[2:] - field[:-2], axis=2)
    edge = np.minimum(1.0, grad / 58) * np.minimum(exterior[2:], exterior[:-2])
    score = cv2.GaussianBlur(edge.mean(1)[:, None], (1, 5), 0.9).ravel()
    loc = int(np.argmax(score[7:-7])) + 8
    return loc, float(score[loc - 1])


def context(image, mask):
    rgb = resize(image, 256).astype("f")
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    inside = resize(mask, 64) > 0.24
    hole = cv2.dilate(inside.astype("uint8"), np.ones((5, 5), "uint8"))
    if hole.all():
        hole = inside.astype("uint8")
    assert not hole.all()
    small = resize(rgb, 64).round().astype("uint8")
    # Interpolate only within the estimate, never use a crop as a tile.
    filled = cv2.inpaint(small, hole, 4, cv2.INPAINT_NS).astype("f")
    pos, weight = boundary(filled, 1.0 - hole)
    scale = []
    for n in reversed(LEVELS):
        y, d = split(y)
        valid = resize((1 - hole).astype("f"), n)
        power = np.mean(d * d, 2)
        # Shrink energy near missing areas toward the visible mean.
        mean = (power * valid).sum() / max(0.01, valid.sum())
        count = resize(valid, 8)
        rms = np.sqrt((resize(power * valid, 8) + 0.08 * mean) / (count + 0.08))
        scale.append(rms)
    return filled, np.stack(scale[::-1], axis=2), pos, weight, float(hole.mean())


def warp(field, source, dest):
    n = len(field)
    y, x = np.mgrid[:n, :n].astype("f")
    pos = (y + 0.5) * 64 / n
    # Hold the top and bottom fixed while aligning the dominant transition.
    strength = np.minimum(pos / dest, (64 - pos) / (64 - dest))
    return cv2.remap(
        field,
        x,
        y + np.float32(source - dest) * strength * n / 64,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def combine(samples):
    heights = np.array([x[2] for x in samples])
    weights = np.array([x[3] for x in samples])
    horizon = float(np.average(heights, weights=MASS * (0.10 + weights)))
    colors = []
    texture = []
    for color, energy, h, conf, _ in samples:
        src = horizon + np.clip(h - horizon, -14, 14) * min(1.0, conf / 0.2)
        colors.append(resize(warp(color, src, horizon), 32))
        texture.append(warp(energy, src, horizon))
    base = np.einsum("i,ijkl->jkl", MASS, np.stack(colors))
    # Restore part of the contrast lost by combining independent settings.
    center = base.mean((0, 1))
    rgb = (base - center) * 1.21 + center
    gain = np.sqrt(np.einsum("i,ijkl->jkl", MASS, np.square(texture)))
    diagnostics = {
        "edge_rows": heights.tolist(),
        "edge_strength": weights.tolist(),
        "row": horizon,
        "masked": [t[4] for t in samples],
    }
    return (
        np.rint(rgb).clip(0, 255).astype("uint8"),
        np.rint(gain * 4).clip(0, 255).astype("uint8"),
        diagnostics,
    )


def fit_term(item):
    cv2.setNumThreads(1)
    w, modes = item

    @lru_cache(maxsize=18)
    def source(uid):
        rgb = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
        return context(rgb, np.load(path(uid, w)))

    out = []
    for mode in modes:
        rows = []
        for uid, flip in zip(mode["sources"], mode["mirror"], strict=True):
            rgb, energy, *stats = source(uid)
            if flip:
                rgb, energy = rgb[:, ::-1], energy[:, ::-1]
            rows.append((rgb, energy, *stats))
        out.append(combine(rows))
    return w, out


def fit(name):
    sources = json.loads((OLD / (name + "-sources.json")).read_text())
    spec = targets()
    for w, modes in sources.items():
        allowed = set(spec["train"] if name == "base" else spec["lessons"][w])
        assert all(
            len(set(m["sources"])) == 3 and set(m["sources"]) <= allowed for m in modes
        )
    words, colors, texture, meta = [], [], [], {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w, results in pool.map(fit_term, sorted(sources.items())):
            meta[w] = []
            for layout, scale, record in results:
                words.append(w)
                colors.append(layout)
                texture.append(scale)
                meta[w].append(record)
    with np.load(OLD / (name + ".npz")) as archive:
        assert words == archive["words"].tolist()
    np.savez_compressed(
        ROOT / (name + ".npz"), words=words, layout=colors, energy=texture
    )
    (ROOT / (name + "-geometry.json")).write_text(json.dumps(meta, indent=1) + "\n")
    print(name, len(words), np.mean(texture, axis=(0, 1, 2)) / 4, flush=True)


def snapshot():
    files = [ROOT / "weights.json", ROOT / "base.npz", OLD / "base.npz"]
    return {str(p): digest(p) for p in files}


if __name__ == "__main__":
    fit("base")
    before = snapshot()
    fit("lessons")
    assert snapshot() == before
    (ROOT / "retention.json").write_text(
        json.dumps({"before": before, "after": snapshot()}, indent=1) + "\n"
    )
