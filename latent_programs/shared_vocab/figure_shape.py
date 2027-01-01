"""Check head, shoulders, flank and foot structure with independent measurements."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import census_shape, company_shape, gait_shape, near_shape, profile_shape

RULE = "bilateral torso, crown and stance at a secondary peak"


def describe(gray, peaks):
    """Pool oriented edge strength and bilateral support in local head units."""
    if not len(peaks):
        return np.empty((0, 0), "f")
    x, y, d = peaks[:, 1:4].T[:, :, None, None]
    # 10 samples per head diameter. Reflect padding is avoided at frame edges.
    u = (np.arange(40) - 19.5) / 10
    v = (np.arange(96) - 14.5) / 10
    mx, my = np.broadcast_arrays(x + d * u - 0.5, y + d * v[:, None] - 0.5)
    z = cv.remap(
        gray,
        mx.astype("f").reshape(-1, 40),
        my.astype("f").reshape(-1, 40),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    z = z.reshape(-1, 96, 40)
    # Filter each observation independently of its position in the candidate list.
    z = (
        cv.GaussianBlur(z.transpose(1, 2, 0), (5, 5), 0.95)
        .reshape(96, 40, -1)
        .transpose(2, 0, 1)
    )
    gx = z[:, 1:-1, 2:] - z[:, 1:-1, :-2]
    gy = z[:, 2:, 1:-1] - z[:, :-2, 1:-1]
    mag = np.hypot(gx, gy)
    axis = abs(gx) - abs(gy)
    rising = (abs(gx + gy) - abs(gx - gy)) * 0.7071
    # Sum unsigned gradients. Locked signs from a particular shirt or skin
    # tone never enter the comparisons.
    features = []

    def add(val):
        features.append(val.reshape(len(peaks), -1))

    for a, b in [
        (0, 8),
        (8, 13),
        (13, 19),
        (19, 26),
        (26, 38),
        (38, 52),
        (52, 71),
        (71, 93),
    ]:
        m = mag[:, a:b]
        scale = m.mean((1, 2)) + 3
        side = gx[:, a:b].mean(1)
        mirror = -side[:, 19:][:, ::-1]
        side = side[:, :19]
        add(scale)
        for left, right in [(0, 7), (7, 12), (12, 16), (16, 19)]:
            l, r = side[:, left:right], mirror[:, left:right]
            pair = np.maximum(
                np.minimum(l.max(1), r.max(1)), np.minimum(-l.min(1), -r.min(1))
            )
            add(pair / scale)
            add((l + r).std(1) / scale)
            add((l - r).std(1) / scale)
            add((l * r).mean(1) / (scale**2))
        for f, sgn in [(mag, 1), (axis, 1), (rising, -1)]:
            a0 = f[:, a:b].mean(1)
            s = a0[:, :19] + sgn * a0[:, 19:][:, ::-1]
            for l, r in [(0, 7), (7, 12), (12, 16), (16, 19)]:
                add(s[:, l:r].mean(1) / scale)
                add(s[:, l:r].mean(1))
    for aa, bb in [(0, 10), (10, 19), (19, 26), (26, 41), (41, 62), (62, 87)]:
        strip = z[:, aa:bb].mean(1)
        mid = strip[:, 17:23].mean(1)
        outside = (strip[:, :5].mean(1) + strip[:, -5:].mean(1)) * 0.5
        norm = z[:, aa:bb].std((1, 2)) + 4
        add(abs(mid - outside) / norm)
        add(abs(strip[:, :20] - strip[:, 20:][:, ::-1]).mean(1) / norm)
        add(z[:, aa:bb, 16:24].std((1, 2)) / norm)
    return np.hstack(features).astype("f")


@lru_cache(maxsize=1)
def rules():
    return json.loads((profile_shape.HERE / "figure_votes.json").read_bytes())


def features(peaks, measurements, pooled):
    # Condition the *body* vote on identical crown quality for all hypotheses.
    # The true crown and relative scores remain separate inputs to the rule.
    control = measurements.copy()
    control[:, 0] = 4.4
    control[:, 8] = 4.55
    body = gait_shape.scores(control)
    return np.column_stack(
        [
            peaks[:, 0],
            peaks[:, 3:],
            measurements[:, 7],
            body[:, 0],
            body[:, 1],
            abs(body[:, 3]),
            pooled,
        ]
    ).astype("f")


def scan(image):
    """Share the earlier peak search with the first gait pass."""
    g = gait_shape.luminance(image)
    peaks = (
        gait_shape.scan(g, minimum=1.95)
        if min(image.shape[:2]) >= 24
        else np.empty((0, 7))
    )
    earlier = peaks[peaks[:, 0] >= gait_shape.MINIMUM]
    old = []
    if len(earlier):
        old = gait_shape.select(
            g.shape, earlier, gait_shape.scores(gait_shape.describe(g, earlier)), gray=g
        )
    return old, (g, peaks)


def detect(image, shape, rows, size, scan_result, *, extents=None, votes=None):
    g, peaks = scan_result
    if not len(peaks):
        return []
    m = gait_shape.describe(g, peaks)
    values = gait_shape.scores(m)
    if extents is not None:
        extents.extend(values)
    X = features(peaks, m, describe(g, peaks))
    confidence = near_shape.evaluate(X, rules())
    if votes is not None:
        votes.extend(confidence)
    return select(image, shape, rows, size, g.shape, peaks, values, confidence)


def select(image, shape, rows, size, grid_shape, peaks, values, confidence):
    others = list(company_shape.heads(rows, np.asarray(shape[::-1]) / size))
    factors = np.array(shape[::-1]) / np.array(grid_shape[::-1])
    result = []
    for peak, (local, bottom, width, shift), prob in zip(
        peaks, values, confidence, strict=True
    ):
        if prob < -0.35:
            continue
        _, px, py, d, *_ = peak
        x, y = np.asarray([px, py]) * factors
        diameter = d * factors[1]
        parts = gait_shape.outline(grid_shape, peak, [bottom, width, shift])
        if company_shape.covered(rows, size, parts):
            continue
        distance = min(
            (company_shape.separation((x, y, diameter), other) for other in others),
            default=9.0,
        )
        support = census_shape.stance(image, shape, x, y, diameter, bottom, shift)
        score = (
            prob
            + 0.67 * support
            + 0.68 * bool(others)
            + 0.7 * max(0, 1 - distance / 3)
            + 0.32 * local
            + 0.22 * (bottom - 5.5)
        )
        # At small diameters a near-vertical stance can confirm a less
        # distinct head. Do not let accepted siblings provide fresh votes.
        small = (
            diameter < 6
            and bottom > 3.4
            and support > 1
            and abs(shift) < 0.31
            and prob > 0.30
        )
        if score < 3 and not small:
            continue
        result.append(
            (
                float(score),
                parts,
                {
                    "body_vote": round(float(prob), 5),
                    "stance": round(float(support), 5),
                    "small_stance": bool(small),
                    "prior_heads": len(others),
                },
            )
        )
    return sorted(result, key=lambda r: -r[0])


def insert(rows, size, found, *, trace=False):
    """Reject a new body when its head and trunk are both hidden."""
    from .object_shapes import reindex

    combined = gait_shape.insert(rows, size, found, trace=trace, rule=RULE)
    if combined is rows:
        return rows
    scale = 160 / max(size)
    covered = np.zeros(
        tuple(np.rint(np.asarray(size)[::-1] * scale).astype(int)), np.uint8
    )
    reject = set()
    j = len(combined) - 1
    while j >= 0:
        part, q, info = combined[j]
        tag = info.get("rule") if isinstance(info, dict) else info

        def footprint(poly, scale=scale):
            return np.rint((np.asarray(poly) * scale - 0.5) * 256).astype("i4")

        if tag == RULE and part.get("parent") == j - 1:
            visible = []
            mask = np.zeros_like(covered)
            for k in (j, j - 1):
                view = np.zeros_like(mask)
                cv.fillPoly(view, [footprint(combined[k][1])], 1, shift=8)
                visible.append((view & (1 - covered)).sum() / max(1, view.sum()))
                mask |= view
            if max(visible) < 0.5:
                reject.update((j - 1, j))
            else:
                covered |= mask
            j -= 2
        else:
            cv.fillPoly(covered, [footprint(q)], 1, shift=8)
            j -= 1
    if len(combined) == len(rows) + len(reject):
        return rows
    return reindex(combined, [j for j in range(len(combined)) if j not in reject])
