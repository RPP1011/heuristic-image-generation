"""Check grouping, scale and orientation before accepting a second interpretation."""

import numpy as np

from . import flank_shape, outline_shape, profile_shape
from .object_shapes import duplicate_person


def centered(gray, x, y, d):
    head = np.array([[x - 0.51 * d, y - 0.61 * d], [x + 0.51 * d, y + 0.61 * d]])
    votes = flank_shape.resample(gray, head)
    if votes is not None:
        return 0.5 * sum(votes)


def bracket(gray, x, y, d):
    return [centered(gray, x, y, d * scale) for scale in (0.88, 1.14)]


def inconsistent(gray, head):
    """Check for contradictions at both neighboring widths."""
    x, y = (head.max(0) + head.min(0)) / 2
    scores = bracket(gray, x, y, np.ptp(head[:, 0]) / 1.02)
    return all(v is not None and v < -1.85 for v in scores)


def upright(gray, x, y, d, value):
    """Require support at nearby scales and compare all other upright axes."""
    if value < 0.85:
        return
    bracketing = bracket(gray, x, y, d)
    if None in bracketing:
        return
    support = 0.6 * value + 0.2 * sum(bracketing)
    if support <= 1.23:
        return
    alternative = []
    for _ in range(3):
        x, y = y, gray.shape[1] - 1 - x
        gray = np.rot90(gray)
        score = centered(gray, x, y, d)
        if score is None:
            return
        alternative.append(score)
    strongest = max(alternative)
    if support - 0.22 * strongest <= 2.38:
        return
    return {
        "scale_support": round(support, 4),
        "other_orientation": round(strongest, 4),
    }


def neighbor(x, y, d, heads):
    """Locate a separate head near the same level, with perspective tolerance."""
    matches = []
    for h in heads:
        u, v = (h.min(0) + h.max(0)) * 0.5
        width = np.ptp(h[:, 0]) / 1.02
        if width <= 0:
            continue
        dx, dy = abs(x - u) / d, abs(y - v) / d
        ratio = abs(np.log(width / d))
        if 1.03 <= dx <= 16 and dy < 1.4 and ratio < 0.44:
            matches.append((0.66 * ratio + 0.073 * dy + 0.013 * dx, dx, dy, ratio))
    return min(matches) if matches else None


def support(pose):
    (
        _,
        raw,
        _,
        _,
        d,
        _,
        _,
        _,
        _,
        shoulder,
        rel,
        small,
        up,
        big,
        aligned,
        alt,
        rim,
        sh,
        left,
        right,
        leg,
        _,
        _,
    ) = pose
    return (
        0.25 * (raw + up + small + big)
        + 0.12 * rel
        + 0.06 * aligned
        + 0.18 * (left + right)
        + 0.18 * sh
        + 0.15 * (up - alt)
        + 0.12 * np.log(d / 10)
        + 0.08 * (shoulder - 1)
        + 0.2 * (leg - 0.15)
        - 0.01 * rim
    )


def propose(gray, items):
    # Freeze the existing heads. Newly proposed heads cannot vote for each other.
    scale = items.size / gray.shape[1::-1]
    heads = [q / scale for r, q, _ in items.rows if r.get("role") == "person_head"]
    if not heads or min(gray.shape) < 24:
        return
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    peaks = profile_shape.candidates(
        gray,
        weights,
        minimum=3.45,
        limit=None,
        scales=(3.9, 4.8, *profile_shape.SCALES[:12]),
    )
    for raw, x, y, d, patch in peaks:
        x, y, d = map(float, (x, y, d))
        room = (len(gray) - y) / d
        if not (
            0.97 < room < 10
            and y > 0.36 * d
            and 0.34 * d < x < gray.shape[1] - 0.34 * d
        ):
            continue
        link = neighbor(x, y, d, heads)
        if (
            not link
            or (patch[7:] * weights[7:]).sum() < 0.65
            or (patch[:4] * weights[:4]).sum() < 0.44
        ):
            continue
        anchor = (
            np.array([[x - 0.51 * d, y - 0.61 * d], [x + 0.51 * d, y + 0.61 * d]])
            * scale
        )
        if duplicate_person(items.rows, anchor) or flank_shape.on_vessel(
            items.rows, anchor
        ):
            continue
        pose, shapes = outline_shape.pose_at(gray, (raw, x, y, d, patch), screen=False)
        if pose[12] - pose[15] < -0.2 or min(pose[11], pose[13]) < 2.25:
            continue
        local, wide = flank_shape.score(gray, pose)
        penalty, dx, dy, ratio = link
        score = (
            0.5 * (local + wide)
            + 0.4 * (support(pose) - 4)
            - 2.4 * penalty
            + 0.23 * (room < 4.5)
        )
        if score < 0.04:
            continue
        if room >= 4.35 and not pose[-2]:
            wider = profile_shape.fit_body(gray, x, y, 1.25 * d)[0]
            shapes = [wider[0], shapes[1], *wider[2:]]
        yield (
            float(score),
            [(r, q / gray.shape[1::-1]) for r, q in shapes],
            {
                "level_difference": round(float(dy), 4),
                "horizontal_separation": round(float(dx), 4),
                "log_width_difference": round(float(ratio), 4),
                "local_vote": round(local, 4),
                "bilateral_vote": round(wide, 4),
            },
        )


def extend(gray, items):
    from .distant_shape import append
    from .object_shapes import FELLOW_RULE

    return append(items, list(propose(gray, items)), rule=FELLOW_RULE)
