"""Find small standing figures with sustained paired edges below the shoulders."""

import cv2
import numpy as np

from . import profile_shape
from .group_shape import directions, rim_strength
from .relative_shape import votes


def candidates(gray):
    """Use independent maxima for the crown, jaw and shoulders at small scales."""
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    peaks = []
    for cells, d in profile_shape.pyramid(gray, (3.6, 4.8, 6.4, 8.6, 11.5)):
        scores = cv2.matchTemplate(cells, weights, cv2.TM_CCORR)
        best = cv2.dilate(scores, np.ones((5, 5), "u1"))
        yy, xx = np.where((scores > 3.76) & (scores == best))
        if not len(xx):
            continue
        x, y = (np.stack([xx, yy]) + 0.25) * d / profile_shape.STEPS - 0.5
        valid = (
            (y > d * 0.4)
            & (y < gray.shape[0] - 1.1 * d)
            & (x > d * 0.4)
            & (x < gray.shape[1] - d * 0.4)
        )
        xx, yy, x, y = [z[valid] for z in (xx, yy, x, y)]
        r = np.arange(profile_shape.GRID)
        patches = cells[
            yy[:, None, None] + r[None, :, None], xx[:, None, None] + r[None, None, :]
        ]
        v = (patches * weights).sum((2, 3))
        peaks.append(
            np.column_stack(
                [
                    x,
                    y,
                    np.full_like(x, d),
                    scores[yy, xx],
                    v[:, :4].sum(1),
                    v[:, 4:7].sum(1),
                    v[:, 7:].sum(1),
                ]
            )
        )
    if not peaks:
        return
    rows = np.vstack(peaks).round(4).astype("f")
    rows = rows[
        (rows[:, 3] > 3.76)
        & (rows[:, 4] > 0.85)
        & (rows[:, 5] > 0.64)
        & (rows[:, 6] > 0.68)
    ]
    x, y, d = rows[:, :3].T
    drop = np.zeros(len(x), bool)
    for i in np.argsort(-rows[:, 3]):
        if drop[i]:
            continue
        yield tuple(map(float, rows[i]))
        drop |= (x - x[i]) ** 2 + (y - y[i]) ** 2 < (0.84 * np.maximum(d[i], d)) ** 2


def paired(block, width):
    """On each scan line require opposite polarities at the two flanks."""
    center = 21
    left = block[:, center - width : center - 3]
    right = block[:, center + 4 : center + width + 1]
    inner = block[:, center - 3 : center + 4]
    outer = np.hstack([block[:, : center - width], block[:, center + width + 1 :]])
    sides = []
    for sign in (1, -1):
        a = (sign * left).max(1)
        b = (-sign * right).max(1)
        sides.append(np.stack([np.minimum(a, b), np.maximum(a, b)]))
    weak, strong = np.maximum(*sides).mean(1)
    return (
        float(weak / (5 + abs(outer).mean())),
        float(weak / (5 + abs(inner).mean())),
        float(weak / (6 + strong)),
    )


def continuity(gray, x, y, d):
    """Contrast the two sides of the figure with its interior and surroundings."""
    dy, dx = np.mgrid[-16:69, -23:24] * 0.10
    patch = cv2.remap(
        gray.astype("f"),
        (x + dx * d).astype("f"),
        (y + dy * d).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    horizontal = patch[:, 4:] - patch[:, :-4]
    vertical = patch[4:, 2:-2] - patch[:-4, 2:-2]
    torso, inside, balance = paired(horizontal[24:44], 15)
    legs, lower, _ = paired(horizontal[44:65], 12)
    above = paired(horizontal[:10], 12)[0]
    upright = float(
        abs(horizontal[24:65, 8:35]).mean() / (2 + abs(vertical[22:63, 8:35]).mean())
    )
    if (
        balance <= 0.38
        or torso <= 1.05
        or inside <= 1.05
        or legs <= 1
        or lower <= 0.82
        or upright <= 0.73
        or above >= 2
    ):
        return None
    bonus = (
        0.23 * np.log(0.1 + inside)
        + 0.27 * np.log(0.1 + legs)
        + 0.16 * np.log(0.1 + lower)
        - 0.18 * np.log(0.3 + above)
        + 0.14 * np.log(0.25 + upright)
    )
    return bonus, {
        "torso_contrast": round(torso, 4),
        "leg_contrast": round(legs, 4),
        "overhead_contrast": round(above, 4),
    }


def verify(gray, peak):
    x, y, d, raw, _, _, shoulder = peak
    if (len(gray) - y) / d >= 15:
        return
    relative = float(votes(gray, x, y, d).sum())
    if raw + 0.18 * relative <= 3.9:
        return
    up, *other = directions(gray, x, y, d)
    gap = up - max(other)
    if gap <= 0.61 or rim_strength(gray, x, y, d) >= 5:
        return
    parts, sh, sides, leg, standing = profile_shape.fit_body(gray, x, y, d)
    left, right = sorted(sides)
    if not standing or sh <= 0.15 or left <= 0.26 or leg <= 0.23:
        return
    strengths, aligned = profile_shape.align(gray, x, y, d)
    score = (
        0.5 * (raw + np.mean(strengths))
        + 0.12 * relative
        + 0.06 * aligned
        + (left + right) * 0.2
        + sh * 0.16
        + 0.35 * (left - 0.5)
        + 0.25 * (shoulder - 1)
        + 0.3 * (right - 0.75)
        + 0.15 * np.log(d / 10)
    )
    if score <= 4.35:
        return
    edges = continuity(gray, x, y, d)
    if edges is None or score + edges[0] < 5:
        return
    return (
        float(score + edges[0]),
        [(role, q / gray.shape[1::-1]) for role, q in parts],
        {
            **edges[1],
            "orientation_gap": round(gap, 4),
            "profile": round(float(score), 4),
        },
    )


def propose(gray):
    """Input is the unpadded working frame with its longest side at 160 pixels."""
    if min(gray.shape) < 24:
        return
    for peak in candidates(gray):
        result = verify(gray, peak)
        if result is not None:
            yield result
