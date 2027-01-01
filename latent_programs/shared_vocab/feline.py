"""Localize a frontal cat head using signed directional votes and ear edges.

The shared tables come from RGB landmarks in measure_feline.py. No full
images, annotation files, or training coordinates are read at inference.
The first table searches the scene, the second checks nearby head poses.
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MIN_COARSE = 1.49
MIN_COMBINED = 3.64
MIN_EAR = 24
MIN_PAIR = 70
G = 12
P = 3
S = G * P
SCALES = (24, 29, 35, 42, 51, 62, 75, 91, 110, 133)
TABLE = Path(__file__).resolve().parents[1] / "run/shared_vocab/cat_votes.json"


@lru_cache(maxsize=1)
def tables():
    data = json.loads(TABLE.read_bytes())
    return tuple(
        np.asarray(data[key], "f") / data["units"] for key in ("coarse", "aligned")
    )


def features(b):
    """Six unsigned and twelve signed normals per contrast-normalized cell."""
    a = b.astype("f")
    x = cv2.Sobel(a, -1, 1, 0, ksize=1)
    y = cv2.Sobel(a, -1, 0, 1, ksize=1)
    r, t = cv2.cartToPolar(x, y)
    t *= 6 / np.pi
    k = t.astype("i")
    d = t - k
    r = r**0.70
    desc = np.zeros((b.size, 12), "f")
    indices = np.arange(b.size)
    desc[indices, k.ravel() % 12] = (r * (1 - d)).ravel()
    desc[indices, (k.ravel() + 1) % 12] = (r * d).ravel()
    blurred = cv2.GaussianBlur(desc.reshape((*b.shape, 12)), (7, 7), 1.35)
    g = blurred[::P, ::P]
    unsigned = g[:, :, :6] + g[:, :, 6:]
    energy = cv2.blur((unsigned**2).sum(2), (3, 3))
    norm = 1 / np.sqrt(energy + 2)
    unsigned = np.minimum(0.77, unsigned * norm[:, :, None])
    signed = np.minimum(0.66, g * norm[:, :, None])
    return np.concatenate([unsigned, signed], axis=2)


def pyram(img):
    for w in SCALES:
        if w > min(img.shape) * 1.3:
            break
        level = cv2.resize(
            img,
            None,
            fx=S / w,
            fy=S / w,
            interpolation=cv2.INTER_LINEAR if S > w else cv2.INTER_AREA,
        )
        a = features(level)
        yield np.pad(a, [(3, 3), (3, 3), (0, 0)]), w


def detect(img, W):
    out = []
    for h, w in pyram(img):
        v = cv2.matchTemplate(h, W, cv2.TM_CCORR)
        a, b = np.unravel_index(v.argmax(), v.shape)
        out.append(
            (
                float(v[a, b]),
                (b - 3 + (G - 1) / 2) * w / G,
                (a - 3 + (G - 1) / 2) * w / G,
                w,
                h[a : a + G, b : b + G].copy(),
            )
        )
    return sorted(out, reverse=True, key=lambda a: a[0])


def align(g, x, y, w, theta):
    t = np.arange(-4 * P, S + 4 * P, dtype="f") - (S - P) / 2
    xx, yy = np.meshgrid(t, t)
    a, b = np.cos(theta) * w / S, np.sin(theta) * w / S
    crop = cv2.remap(
        g,
        (x + a * xx - b * yy).astype("f"),
        (y + b * xx + a * yy).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return features(crop)[2:-2, 2:-2]


def alignments(g, x, y, w):
    for t in (-0.16, 0, 0.16):
        for scale in (0.91, 1.06, 1.24):
            yield align(g, x, y, w * scale, t), w * scale, t


def peak(g, x, y, w, W):
    best = None
    for f, width, t in alignments(g, x, y, w):
        v = cv2.matchTemplate(f, W, cv2.TM_CCORR)
        a, b = np.unravel_index(v.argmax(), v.shape)
        xy = np.array([b - 2, a - 2]) * width / G
        pos = (
            np.array([x, y])
            + np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ xy
        )
        if best is None or v[a, b] > best[0]:
            best = (float(v[a, b]), *pos, width, t, f[a : a + G, b : b + G])
    return best


def face(gray, x, y, w, t):
    xx, yy = np.meshgrid(*([np.arange(80, dtype="f") / 80 - 0.5] * 2))
    a, b = float(np.cos(t) * w), float(np.sin(t) * w)
    return cv2.remap(
        gray.astype("f"),
        (x + a * xx - b * yy).astype("f"),
        (y + b * xx + a * yy).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def score_pair(g):
    """Fit converging flanks. A single edge cannot support both sides."""

    def tip(g):
        x, y, a, b = np.meshgrid(
            np.arange(59, 77, 2),
            np.arange(3, 22, 2),
            np.arange(-0.55, 0.24, 0.2),
            [-0.55, -0.8, -1.05, -1.30, -1.55],
            indexing="ij",
        )
        v = (a - b > 0.60) & (a - b < 1.51)
        x, y, a, b = [t[v][:, None].astype("f") for t in [x, y, a, b]]

        def flank(slope):
            dist = np.arange(3, 19, dtype="f") / np.sqrt(1 + slope * slope)
            mid = x + dist * slope

            def side(k):
                return cv2.remap(
                    g,
                    mid + k,
                    y + dist - k * slope,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )

            gap = side(2.3) - side(-2.3)
            return np.clip(gap, -60, 60).mean(1)

        outer = flank(a)
        inner = flank(b)
        raw = np.maximum(np.minimum(outer, -inner), np.minimum(-outer, inner))
        rel = raw * np.exp(-((x.ravel() - 67) ** 2 + (y.ravel() - 9) ** 2) / 190)
        k = rel.argmax()
        return [
            float(rel[k]),
            float(x[k, 0]),
            float(y[k, 0]),
            float(a[k, 0]),
            float(b[k, 0]),
            float(outer[k]),
        ]

    return [tip(g[:, ::-1]), tip(g)]


def verify_peak(gray, raw, x, y, w, fine):
    """Run the same alignment and ear checks on every surviving location."""
    refined, cx, cy, size, angle, grid = peak(gray, x, y, w, fine)
    score = raw + refined
    if score < MIN_COMBINED:
        return None
    ear_pair = score_pair(face(gray, cx, cy, size, angle))
    edges = [q[0] for q in ear_pair]
    if min(edges) < MIN_EAR or sum(edges) < MIN_PAIR:
        return None
    evidence = (grid * fine).sum(axis=2)
    return {
        "center": [float(cx), float(cy)],
        "size": size,
        "angle": angle,
        "ears": ear_pair,
        "coarse": raw,
        "refined": refined,
        "score": score,
        "votes": [
            float(a.sum())
            for a in (
                evidence[:5, :5],
                evidence[:5, 7:],
                evidence[:5, 5:7],
                evidence[5:10],
                evidence[10:],
            )
        ],
    }


def unmirror(observation, width):
    """Return a reflected estimate in the original unpadded camera frame."""
    x, y = observation["center"]
    a, b = observation["ears"]
    left, right, *rest = observation["votes"]
    # The 80-pixel chip is centered at 40. Its reversed array is centered
    # at 39. One bin restores the convention used by each fitted flank.
    return {
        **observation,
        "center": [width - 1 - x, y],
        "angle": -observation["angle"],
        "ears": [[b[0], b[1] - 1, *b[2:]], [a[0], a[1] + 1, *a[2:]]],
        "votes": [right, left, *rest],
    }


def local_peaks(gray):
    """Find distinct responses including two animals at the same scale."""
    if min(gray.shape) < 24:
        return
    coarse, fine = tables()
    seeds = []
    for h, w in pyram(gray):
        v = cv2.matchTemplate(h, coarse, cv2.TM_CCORR)
        high = cv2.dilate(v, np.ones((5, 5), "u1"))
        for a, b in np.argwhere((v >= MIN_COARSE) & (v == high)):
            seeds.append(
                (
                    float(v[a, b]),
                    (b - 3 + (G - 1) / 2) * w / G,
                    (a - 3 + (G - 1) / 2) * w / G,
                    w,
                )
            )
    visited = []
    for raw, x, y, w in sorted(seeds, key=lambda row: -row[0]):
        if any(
            (x - u) ** 2 + (y - v) ** 2 < (0.27 * min(w, d)) ** 2
            and min(w, d) > 0.6 * max(w, d)
            for u, v, d in visited
        ):
            continue
        visited.append((x, y, w))
        hit = verify_peak(gray, raw, x, y, w, fine)
        if hit is not None:
            yield hit


def scan(gray):
    """Compatibility interface for diagnostics requiring a single location."""
    return max(local_peaks(gray), key=lambda q: q["score"], default=None)


def distinct(observations):
    """Consolidate estimates of the same head across scale and reflection."""
    kept = []
    for hit in sorted(observations, key=lambda q: -q["score"]):
        x, y = hit["center"]
        if any(
            (x - a["center"][0]) ** 2 + (y - a["center"][1]) ** 2
            < (0.48 * max(hit["size"], a["size"])) ** 2
            for a in kept
        ):
            continue
        kept.append(hit)
    return kept


def locate_all(gray):
    hits = list(local_peaks(gray))
    hits.extend(unmirror(q, gray.shape[1]) for q in local_peaks(gray[:, ::-1]))
    return distinct(hits)


def locate(gray):
    """Return the best observation for callers asking for a single head."""
    hits = locate_all(gray)
    return hits[0] if hits else None
