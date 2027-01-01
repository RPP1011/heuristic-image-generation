"""Recover the recess, ledges and exposed plinth of a floor-mounted pan.

A compact pan with a measured drain is only a hypothesis. Look for
opposed inner and outer transitions at a shared orientation, measure the
length of each ledge, then check for a separate raised base underneath.
"""

import cv2 as cv
import numpy as np


def _views(gray, outline):
    """Resample the pan in local coordinates, with radii of 32 samples."""
    center = outline.mean(0)
    # Search paired long walls of the cavity with a wider ledge on each side.
    phi = np.deg2rad(np.arange(-60, 61, 3))
    c, s = np.cos(phi), np.sin(phi)
    frames = np.stack([c, s, -s, c], axis=1).reshape(-1, 2, 2)
    radii = np.sqrt(
        2 * np.mean(((outline - center) @ frames.transpose(0, 2, 1)) ** 2, axis=1)
    )
    maps = frames * radii[:, :, None] / 32
    grid = np.mgrid[-40:41, -40:41][::-1].reshape(2, -1).T
    coords = (grid @ maps + center - 0.5).astype("f")
    patches = cv.remap(
        gray.astype("f"), coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).reshape(-1, 81, 81)
    inner = np.arange(10, 22)
    outer = np.arange(25, 37)
    walls = []
    for sign in (-1, 1):
        edge = patches[:, 23:58, ::sign]
        grad = edge[:, :, 4:] - edge[:, :, :-4]
        rise = np.clip(grad[:, :, 38 + inner], -10, 15)
        drop = np.clip(-grad[:, :, 38 + outer], -20, 32)
        score = rise.mean(1)[:, :, None] + 0.45 * drop.mean(1)[:, None, :]
        k = np.argmax(score.reshape(len(phi), -1), axis=1)
        u, v = np.unravel_index(k, score.shape[1:])
        i = np.arange(len(phi))
        walls.append(
            np.stack(
                (
                    inner[u],
                    outer[v],
                    rise.mean(1)[i, u],
                    drop.mean(1)[i, v],
                    (rise > 3).mean(1)[i, u],
                    (drop > 8).mean(1)[i, v],
                ),
                axis=1,
            )
        )
    for j, (left, right) in enumerate(zip(*walls)):
        score = np.minimum(left[2:], right[2:]) @ [1, 0.25, 3, 3]
        score -= 0.12 * abs(left[1] - right[1])
        yield score, patches[j], np.array([left, right]), center, maps[j]


def _caps(field):
    # Extremal outward fall near each pole.
    y = np.arange(14, 37)
    ends = []
    for direction in (-1, 1):
        wall = field[::direction, :]
        strength = wall[38 + y, :] - wall[42 + y, :]
        avg = cv.blur(strength, (5, 1))
        chosen = np.argmax(avg, axis=0)
        ends.append(direction * y[chosen])
    return np.array(ends)


def _pan(gray, outline, drain):
    if len(outline) != 12 or np.min(np.ptp(outline, axis=0)) < 20:
        return []
    _, field, walls, center, frame = max(_views(gray, outline), key=lambda z: z[0])
    if (walls[:, 2:] < [5, 15, 0.6, 0.75]).any():
        return []
    left, right = walls[:, 0].astype(int) * [-1, 1]
    outer = walls[:, 1].astype(int) * [-1, 1]
    # A pair of usable ledges must bracket the recess, without a flange
    # overhanging the drain, and have comparable spans on each side.
    widths = walls[:, 1] - walls[:, 0]
    if min(widths) < 7 or max(widths) > 1.6 * min(widths):
        return []
    hole = (drain - center) @ np.linalg.inv(frame)
    if np.min(hole[:, 0]) <= left or np.max(hole[:, 0]) >= right:
        return []
    limits = _caps(field)
    output = []
    lengths = []
    for edge, tip in zip((left, right), outer):
        lo, hi = sorted((edge, tip))
        # Locate the common run of the inner and outer transitions.
        strip = field[:, :: int(np.sign(edge))]
        a, z = 40 + abs(edge), 40 + abs(tip)
        rise = strip[:, a + 2] - strip[:, a - 2]
        fall = strip[:, z - 2] - strip[:, z + 2]
        votes = np.convolve((rise > 2) & (fall > 8), np.ones(7), mode="same")
        gaps = np.where(votes < 4)[0] - 40
        top = max(gaps[gaps < 0], default=-35)
        bottom = min(gaps[gaps >= 0], default=35)
        if bottom - top < 30:
            return []
        lengths.append(bottom - top)
        output.append(
            (
                "footrest",
                np.array([[lo, top], [hi, top], [hi, bottom], [lo, bottom]]) @ frame
                + center,
            )
        )
    if max(lengths) > 1.3 * min(lengths):
        return []
    # Find the inlet cap and toe below the lip. Follow any local rise
    # before the much larger exterior drop.
    mid = round((left + right) / 2)
    band = field[:, 40 + mid - 5 : 40 + mid + 6].mean(1)
    caps = []
    for sign, r in zip((-1, 1), limits):
        wall = round(sign * np.median(r[40 + mid - 5 : 40 + mid + 6]))
        depth = np.arange(3, 11)
        y = 40 + sign * (wall - depth)
        rise = band[y + sign * 2] - band[y - sign * 2]
        peak = depth[np.argmax(rise)] if np.max(rise) > 6 else np.median(depth)
        caps.append(sign * (wall - peak))
    t = min(caps[0], hole[:, 1].min() - 2)
    b = max(caps[1], hole[:, 1].max() + 2)
    if max(-t, b) > 33 or b - t < 35:
        return []
    # Fit a rounded trough from observed wall positions and caps.
    x, y = (left + right) / 2, (t + b) / 2
    r = (right - left) / 2
    radius = min(r, 0.25 * (b - t))
    angles = np.arange(12) * np.pi / 6 + np.pi / 12
    px = x + r * np.cos(angles)
    py = y + radius * np.sin(angles) + np.sign(np.sin(angles)) * ((b - t) / 2 - radius)
    output.append(("toilet_bowl", np.stack([px, py], 1) @ frame + center))
    return output


def _base(gray, outline):
    # Search for a second front lip below the first by sampling in the frame
    # of the measured silhouette. A pan flush with the floor has only one.
    width = np.ptp(outline[:, 0])
    if width < 26:
        return None
    scale = width / 48
    cx = outline[:, 0].mean()
    x = cx + np.arange(-20, 21) * scale
    front = np.full(len(x), -np.inf)
    for (x1, y1), (x2, y2) in zip(outline, np.roll(outline, -1, 0)):
        if abs(x2 - x1) < 0.1:
            continue
        m = (x1 - x) * (x2 - x) <= 0
        front[m] = np.maximum(front[m], y1 + (x[m] - x1) * (y2 - y1) / (x2 - x1))
    if not np.isfinite(front).all():
        return None
    offsets = np.arange(-9, 32)
    y = front[None, :] + offsets[:, None] * scale
    field = cv.remap(
        gray.astype("f"),
        np.broadcast_to(x, y.shape).astype("f"),
        (y - 0.5).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    grad = field[:-4] - field[4:]
    pos = offsets[2:-2]
    edges = []
    for lo, hi in ((-5, 4), (9, 26)):
        rows = np.flatnonzero((pos >= lo) & (pos <= hi))
        scores = np.clip(grad[rows, 5:-5], -12, 32).mean(1)
        j = rows[scores.argmax()]
        near = np.clip(j + np.arange(-3, 4), 0, len(grad) - 1)
        ids = near[grad[near].argmax(0)]
        edges.append((pos[j], pos[ids], grad[ids, np.arange(len(x))]))
    top, first, a = edges[0]
    bottom, last, b = edges[1]
    if bottom - top < 9 or (last * scale + front).max() >= len(gray) - 1:
        return None
    if np.minimum(a[7:-7], b[7:-7]).mean() < 16:
        return None
    # A raised lip should brighten again before the transition to the floor.
    columns = np.arange(len(x))
    wall = field[(first + last) // 2 - offsets[0], columns]
    lip = field[last - 2 - offsets[0], columns]
    if ((lip - wall)[7:-7] > 8).mean() < 0.7:
        return None
    # Both halves should support the same raised front. Reject seams or tiles
    # interrupted along the bottom rim, and horizontal lines without curvature.
    ends = []
    for step in (-1, 1):
        side = np.arange(20, 20 + step * 20, step)
        ok = (b[side] > 11) & (a[side] > 10)
        if ok[:13].sum() < 10:
            return None
        stop = np.flatnonzero(np.convolve(ok.astype(int), np.ones(4), mode="valid") < 2)
        edge = min(18, int(stop[0] + 1) if len(stop) else 18)
        ends.append(20 + step * edge)
    idx = np.rint(np.linspace(*ends, 6)).astype(int)
    top_y = front + first * scale
    bottom_y = front + last * scale
    if min(np.median(bottom_y[17:24]) - bottom_y[idx[[0, -1]]]) < 2 * scale:
        return None
    indices = np.r_[idx, idx[::-1]]
    heights = np.r_[top_y[idx], bottom_y[idx[::-1]]]
    return np.stack([x[indices], heights], 1)


def _drain(gray, hole):
    """Check a dark center surrounded on all sides by the cavity floor."""
    if len(hole) < 4:
        return False
    center = hole.mean(0)
    scales = np.array([0.35, 0.65, 1.3, 1.6, 2.0])[:, None, None]
    rings = center + (hole - center)[None] * scales
    v = cv.remap(
        gray.astype("f"),
        (rings - 0.5).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    rise = v[2:].mean(0) - v[:2].mean(0)
    return np.mean(rise > 18) >= 0.8


def refine(rows, size, gray, rgb, *, trace=False):
    """Insert supported parts under an existing toilet, leaving its drain visible."""
    from .object_shapes import FORMS, reindex

    extra = []
    owners = []
    factor = np.asarray(size) / gray.shape[::-1]
    for j, (part, q, _) in enumerate(rows):
        if part.get("role") != "toilet":
            continue
        children = {
            a.get("role"): np.asarray(p) / factor
            for a, p, _ in rows
            if a.get("parent") == j
        }
        if "toilet_drain" not in children or not _drain(gray, children["toilet_drain"]):
            continue
        outline = np.asarray(q) / factor
        proposals = _pan(gray, outline, children["toilet_drain"])
        if not proposals:
            continue
        base = _base(gray, outline)
        if base is not None:
            proposals.append(("toilet_base", base))
        if len(rows) + len(extra) + len(proposals) > 96:
            continue
        for role, xy in proposals:
            if role in children:
                continue
            binding = {"role": role, "parent": j, "form": FORMS[role]}
            rule = (
                "paired edges flanking drain"
                if role != "toilet_base"
                else "second curved front below lip"
            )
            info = (
                {
                    "method": "grayscale rules",
                    "inferred_role": role,
                    "rule": rule,
                    "uncertain": True,
                }
                if trace
                else rule
            )
            extra.append((binding, np.clip(xy * factor, 0, size), info))
            owners.append(j)
    if not extra:
        return rows
    order = []
    for j in range(len(rows)):
        order.append(j)
        order.extend(len(rows) + k for k, owner in enumerate(owners) if owner == j)
    return reindex(rows + extra, order)
