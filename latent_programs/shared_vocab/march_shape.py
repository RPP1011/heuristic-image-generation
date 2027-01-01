"""Check upright silhouettes using measurements around an estimated ground contact."""

import json
from functools import lru_cache

import cv2
import numpy as np

from . import pedestrian_shape
from .group_shape import directions
from .profile_shape import HERE
from .relative_shape import votes


@lru_cache(None)
def axes():
    return np.meshgrid(
        np.arange(-32, 33, dtype="f") / 48, np.arange(-60, 13, dtype="f") / 48
    )


def describe(gray, x, y, height):
    """Measure a whole upright outline at an independently proposed foot position."""
    u, v = axes()
    tile = cv2.remap(
        gray,
        (x + height * u).astype("f"),
        (y + height * v).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    a = cv2.GaussianBlur(tile, (5, 5), 0.95)
    dy, dx = np.gradient(a)
    mag = np.hypot(dx, dy)
    scale = mag + cv2.blur(mag, (11, 11)) + 3
    sx, sy = dx / scale, dy / scale
    # Compare opposite sides in each row at a range of widths.
    left = dx[:, :32][:, ::-1]
    right = -dx[:, 33:]
    outer = 0.5 * (abs(left[:, 16:]).mean(1) + abs(right[:, 16:]).mean(1))
    center = abs(dx[:, 30:35]).mean(1)
    mid = a[:, 30:35].mean(1)
    vals = []
    for i, j in [(1, 7), (2, 12), (6, 16)]:
        a0, b0 = left[:, i:j], right[:, i:j]
        strong = np.maximum(
            np.minimum(a0.max(1), b0.max(1)), np.minimum(-a0.min(1), -b0.min(1))
        )
        peer = np.maximum(abs(a0).max(1), abs(b0).max(1))
        rel = np.minimum(
            abs(a[:, 32 - j : 33 - i] - mid[:, None]).max(1),
            abs(a[:, 32 + i : 33 + j] - mid[:, None]).max(1),
        )
        vals.extend(
            [
                strong / (peer + 3),
                strong / (outer + 4),
                strong / (center + 4),
                peer / (outer + 4),
                rel / (outer * 6 + 9),
                np.minimum(abs(a0.mean(1)), abs(b0.mean(1))) / (outer + 4),
            ]
        )
    # Verify shoulders, hips and legs, and check for continuation outside.
    vals.extend(
        [
            abs(dx[:, 21:44]).mean(1) / (abs(dy[:, 21:44]).mean(1) + 2),
            abs(dy[:, 27:38]).mean(1) / (outer + 2),
            center / (outer + 4),
            outer / (outer + 10),
        ]
    )
    z = np.stack(vals, axis=1).clip(-4, 8)
    b = cv2.blur(z, (1, 7))[6:68:5]
    top = b[0]
    foot = b[-1]
    edges = np.r_[
        b.ravel(),
        b[2:6].mean(0) - top,
        b[6:11].mean(0) - foot,
        b[3:10].mean(0),
        b[4:10].min(0),
    ]
    # Store left and right agreement, independently of the sign of shading.
    field = np.stack([abs(sx), abs(sy), sx**2 - sy**2, sx * sy, sx, sy], axis=2)
    l = field[:, 12:33]
    r = field[:, 32:53][:, ::-1] * np.array([1, 1, 1, -1, -1, 1], "f")
    grid = cv2.GaussianBlur(
        np.concatenate([l + r, l * r, abs(l - r)], axis=2), (7, 7), 1.8
    )
    return np.r_[edges, grid[8:66:4, 4::4].ravel()]


def basic(row):
    vote, x, y, height, head, u, t, d, rel, up, alt = row
    return [
        vote,
        head,
        rel,
        up,
        alt,
        up - alt,
        abs(u - x) / d,
        abs(t - y + height - 0.64 * d) / d,
        np.log(d),
    ]


def measurements(gray, proposal):
    strength, x, y, h = proposal[:4]
    head, cx, cy, d = pedestrian_shape.locate(gray, x, y, h)
    up, *others = directions(gray, cx, cy, d)
    relative = float(votes(gray, cx, cy, d).sum())
    features = np.r_[
        basic((strength, x, y, h, head, cx, cy, d, relative, up, max(others))),
        describe(gray, np.float64(x), np.float64(y), np.float64(h)),
    ]
    return features.astype("f").astype(float), (cx, cy, d)


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "march_votes.json").read_bytes())
    center, scale, weights = np.asarray(data["linear"], float) / data["units"]
    index, threshold, vote = np.asarray(data["checks"]).T
    return (
        center,
        scale,
        weights,
        index,
        threshold / data["units"],
        vote / data["units"],
    )


def evaluate(data):
    """Sum a standardized directional comparison and a set of threshold votes."""
    center, scale, weights, index, threshold, vote = parameters()
    linear = np.clip((data - center) / scale, -4, 4) @ weights
    comparisons = np.where(data[..., index] > threshold, vote, -vote).sum(-1)
    return linear + comparisons


@lru_cache(None)
def angles():
    return np.arange(12) * np.pi / 6


def fit(gray, x, y, height, cx, cy, d, pull=0.8):
    # The foot proposal is only a prior. Seek a pair of lateral boundaries
    # at each level, with separate limits at the shoulder, hip and ankle.
    u, v = axes()
    a = cv2.remap(
        gray,
        (x + height * u).astype("f"),
        (y + height * v).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    h = cv2.GaussianBlur(a, (5, 5), 0.85)
    dx = h[:, 4:] - h[:, :-4]
    energy = cv2.blur(abs(dx), (23, 11))
    edge = cv2.blur(dx / (energy + 8), (1, 7))
    dx0 = (cx - x) * 48 / height
    # Feet often end above the proposed baseline. Locate the drop in flank contrast.
    inner = abs(dx[:, 21:40]).mean(1)
    change = cv2.blur(inner[:, None], (1, 5)).ravel()
    extent = np.arange(54, 66)
    cost = (change[extent - 3] - change[extent + 3]) / (
        8 + change[38:54].mean()
    ) - 0.20 * abs(extent - 60)
    end = int(extent[cost.argmax()])
    offsets = np.array([0, 3, 5, 10, 17, 24, 30, 37, 44])
    prior = np.array([2.3, 5.3, 7.0, 7.25, 6.85, 6.2, 5.4, 4.6, 4.2])
    levels = np.rint(16.0 + (end - 16) * offsets / 44).astype(int)
    # Regularize both location and change of width on each side.
    paths = []
    r = np.arange(-7, 8)
    for sign in (-1, 1):
        centers = 30 + dx0 * (1 - offsets / 44) * 0.68 + sign * prior
        at = np.rint(centers).astype(int)[:, None] + r
        local = abs(edge[levels[:, None], at])
        orient = cv2.blur(abs(dx) / (energy + 8), (1, 7))[levels[:, None], at]
        score = (0.7 * local + 0.3 * orient).clip(max=3) - 0.048 * r**2
        score[:1] -= 0.28 * r**2
        score[(at - 30 - dx0 * (1 - offsets[:, None] / 44) * 0.68) * sign < 2] = -10
        penalty = 0.17 * (r[:, None] - r) ** 2
        back = []
        for k in range(1, len(levels)):
            options = score[k - 1, :, None] - penalty
            score[k] += options.max(0)
            back.append(options.argmax(0))
        ids = [score[-1].argmax()]
        for path in reversed(back):
            ids.append(path[ids[-1]])
        paths.append(
            centers * (1 - pull) + pull * at[np.arange(len(levels)), ids[::-1]] - 30
        )
    a, b = paths
    # For separately visible shins, look for a sustained pair of inner edges.
    section = edge[levels[5] : end]
    inward = np.arange(-3, 4)
    mid = int(np.rint((a[6] + b[6] + a[-1] + b[-1]) / 4))
    gap = np.abs(section[:, 30 + mid + inward]).mean(0)
    center = 30 + mid + int(inward[np.argmax(gap - 0.08 * abs(inward))])
    separation = np.minimum(section[:, center - 1], -section[:, center + 1])
    separation = np.maximum(
        separation, np.minimum(-section[:, center - 1], section[:, center + 1])
    )
    split = separation.mean() > 0.24 and min(b[-1] - mid, mid - a[-1]) > 2.5

    def poly(xs, ys):
        return np.clip(
            np.column_stack([x + height * xs / 48, y + height * (ys - 60) / 48]),
            0,
            gray.shape[1::-1],
        )

    shoulder = 12 + (cy - y + height) * 48 / height
    base = levels.astype(float)
    base[0] = min(base[1] - 1, shoulder)

    # Preserve at most six vertices per side in the same editable latent.
    # When the legs merge, retain the strongest changes in outline direction.
    def simplify(side):
        keep = list(range(6 if split else len(base)))
        while len(keep) > 6:
            xx, yy = side[keep], base[keep]
            error = abs(
                np.diff(xx)[:-1] * np.diff(yy)[1:] - np.diff(xx)[1:] * np.diff(yy)[:-1]
            )
            del keep[1 + int(error.argmin())]
        return poly(side[keep], base[keep])

    body = np.vstack([simplify(a), simplify(b)[::-1]])
    theta = angles()
    head = np.stack([cx + d * 0.51 * np.cos(theta), cy + d * 0.61 * np.sin(theta)], 1)
    parts = [("person", body), ("person_head", np.clip(head, 0, gray.shape[1::-1]))]
    if split:
        for sign, side in [(-1, a), (1, b)]:
            leg = poly(
                np.r_[side[5:], mid + sign * 0.7, mid], np.r_[base[5:], end, base[5]]
            )
            parts.append(("leg", leg))
    return parts


def rails(gray, x, y, h):
    """Check for a pair of long straight edges running along the whole proposal."""
    u, v = axes()
    a = cv2.remap(
        gray,
        (x + u * h).astype("f"),
        (y + v * h).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    e = a[14:59, 4:] - a[14:59, :-4]
    e = e / (abs(e) + cv2.blur(abs(e), (13, 5)) + 6)
    # A doorway or a post has two uninterrupted edges of fixed polarity.
    prior = np.minimum(np.abs(e.mean(0)[18:28]).max(), np.abs(e.mean(0)[33:43]).max())
    return float(prior)


def propose(gray, peaks, minimum=1.55):
    for peak in peaks:
        raw, x, y, h = peak[:4]
        if raw < 4.35:
            continue
        evidence, (cx, cy, d) = measurements(gray, peak)
        value = float(evaluate(evidence))
        if value < minimum:
            continue
        vertical = rails(gray, x, y, h)
        # At large scales uninterrupted sides need positive local head
        # evidence. Small silhouettes often merge into a single column.
        if h > 40 and vertical > 0.55 and evidence[2] < 0:
            continue
        shapes = fit(gray, x, y, h, cx, cy, d)
        yield (
            value,
            [(k, q / gray.shape[1::-1]) for k, q in shapes],
            {
                "outline_vote": round(value, 5),
                "ground_vote": round(raw, 5),
                "crown_vote": round(float(evidence[1]), 5),
                "parallel_edges": round(vertical, 5),
            },
        )
