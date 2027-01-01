"""Small interior structures supported by repeated rails, frames or pane boundaries."""

from itertools import pairwise

import cv2 as cv
import numpy as np

from . import blinds_shape


def rect(l, t, r, b):
    return np.array([[l, t], [r, t], [r, b], [l, b]], float)


def unit(g, role, q, rule, **detail):
    scale = g.shape[::-1]
    return 1.0, [(role, np.clip(q / scale, 0, 1))], rule, detail


def blinds(g):
    """Resolve two panels from repeated spacing even if one is interrupted."""
    rows = np.asarray(blinds_shape.seeds(g))
    if len(rows) < 90:
        return
    h, w = g.shape
    rows = rows[rows[:, 2] < h * 0.62]
    if len(rows) < 90:
        return
    # Find a common period over both sides of a break in the slats.
    pitch = np.median(rows[:, 3])
    rows = rows[abs(rows[:, 3] - pitch) < 0.09 * pitch]
    if len(rows) < 90:
        return
    rows = rows[np.argsort(rows[:, 1])]
    clusters = np.split(rows, np.flatnonzero(np.diff(rows[:, 1]) > 1.7 * pitch) + 1)
    candidates = []
    for a in clusters:
        if len(a) < 30:
            continue
        _, x, y, d, s = a.T
        if np.ptp(x) < 1.6 * pitch or np.ptp(y) < 3 * pitch or y.min() > 4 * pitch:
            continue
        # Opposite-signed extrema are displaced by half a cycle.
        tilts = np.linspace(-0.28, 0.28, 57)
        phases = (y[:, None] - (x[:, None] - x.mean()) * tilts) / np.median(d)
        support = abs((s[:, None] * np.exp(2j * np.pi * phases)).mean(0))
        tilt = tilts[support.argmax()]
        if max(support) < 0.70:
            continue
        candidates.append((x, y, tilt))
    for (x, y, u), (a, b, v) in pairwise(candidates):
        if (
            a.min() - x.max() < 3 * pitch
            or a.mean() - x.mean() < 0.34 * w
            or abs(v - u) < 0.06
        ):
            continue
        for X, Y, slope in [(x, y, u), (a, b, v)]:
            l, r = X.min() - pitch, X.max() + pitch
            # A foreground occluder can obscure the lower slats. Check short
            # upper profiles for the same periodicity to recover the width.
            height = int(np.ceil(3.8 * pitch))
            yy = g[:height, :].astype(float)
            amps = abs(
                np.mean(
                    (yy - yy.mean(0))
                    * np.exp(2j * np.pi * np.arange(len(yy))[:, None] / pitch),
                    axis=0,
                )
            )
            widths = np.flatnonzero(amps > 3.5)
            if len(widths):
                for band in np.split(
                    widths, np.flatnonzero(np.diff(widths) > 1.65 * pitch) + 1
                ):
                    if min(band) <= r and max(band) >= l:
                        l = min(l, min(band))
                        r = max(r, max(band) + 1)
            q = rect(l, max(0, Y.min() - 3 * pitch), r, Y.max() + 2.5 * pitch)
            q[:, 1] += (q[:, 0] - X.mean()) * slope
            yield unit(
                g,
                "window_blinds",
                q,
                "adjacent slat planes with shared pitch",
                pitch=float(pitch),
                slope=float(slope),
            )
        break


def frames(g, segments):
    """Repeated framed pieces hung in a column of similar upright rectangles."""
    x, t, r, b = segments.T
    vertical = segments[(abs(x - r) < 2.4) & (abs(t - b) > 10)]
    tops = segments[(abs(t - b) < 2) & (r - x > 10)]
    if len(vertical) < 4 or len(tops) < 2:
        return
    pairs = []
    for x, t, r, b in tops:
        m = (t + b) / 2
        w = r - x
        if m > 0.6 * len(g) or w > 0.38 * g.shape[1]:
            continue
        v = vertical
        L = v[(abs(v[:, 2] - x) < 3) & (abs(v[:, 3] - m) < 3) & (v[:, 1] > m)]
        R = v[(abs(v[:, 0] - r) < 3) & (abs(v[:, 1] - m) < 3) & (v[:, 3] > m)]
        for l in L:
            for a in R:
                h = (l[1] + a[3]) / 2 - m
                if abs(l[1] - a[3]) > 2.5 or not 0.45 * w < h < 1.4 * w:
                    continue
                pairs.append((l[2], m, a[0], h))
    for x, t, r, h in sorted(pairs):
        w = r - x
        for a, b, c, d in pairs:
            if (
                not h * 1.15 < b - t < h * 1.8
                or abs(x - a) + abs(r - c) > w * 0.17
                or abs(h - d) > 0.19 * h
            ):
                continue
            # Exclude busy repeating building facades and machine interiors.
            area = g[max(0, int(t)) : int(b + d), int(x) : int(r)].astype(float)
            if np.std(area) > 36 or np.mean(abs(np.diff(area))) > 15:
                continue
            for q in [rect(x, t, r, t + h + 1), rect(a, b, c, b + d + 1)]:
                yield unit(
                    g,
                    "picture_frame",
                    q,
                    "vertically aligned frames with matched uprights",
                )
            return


def recover(g, rail):
    """Extend a board across uprights when a bright ridge recurs at the same slope."""
    q = rail.copy()
    left, right = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
    slope = (right[1] - left[1]) / (right[0] - left[0])
    x = np.arange(int(left[0]) - 1, 0, -1)
    if len(x) < 9:
        return q
    y = np.rint(left[1] + (x - left[0]) * slope - 0.5).astype(int)
    yy = np.clip(y + np.arange(-4, 5)[:, None], 0, len(g) - 1)
    r = g[yy, x].astype(float)
    strength = r[3:6].max(0) - 0.5 * (r[0] + r[-1])
    last = 0
    for j in range(0, len(x) - 7, 4):
        if (strength[j : j + 8] > 8).sum() >= 4:
            last = j + 5
        if j > last + 8:
            break
    if last >= 10:
        q[[0, 3]] += (x[last] - left[0]) * np.array([1, slope])
    return q


def shelves(g, segments):
    """Three thin horizontal boards terminated by a shared upright."""
    x, t, r, b = segments.T
    spans = segments[(abs(t - b) < 0.16 * abs(r - x)) & (abs(r - x) > 18)]
    ends = segments[(abs(t - b) > 11) & (abs(x - r) < 0.42 * abs(t - b))]
    rails = []
    for x, t, r, b in spans:
        if r <= x:
            continue
        rev = spans[
            (abs(spans[:, 0] - r) < 0.20 * (r - x))
            & (abs(spans[:, 2] - x) < 0.20 * (r - x))
        ]
        for a, y, c, z in rev:
            if not (1 < b - y < 5 and 1 < t - z < 5):
                continue
            rails.append(np.array([[c, z], [a, y], [r, b], [x, t]], float))
    for j, q in enumerate(rails):
        l, u = q.mean(0)
        width = np.ptp(q[:, 0])
        if u > len(g) * 0.54:
            continue
        others = [
            o
            for k, o in enumerate(rails)
            if k != j
            and abs(o.mean(0)[0] - l) < 0.3 * width
            and 0.66 * width < np.ptp(o[:, 0]) < 1.5 * width
            and 0.2 * width < abs(o.mean(0)[1] - u) < 0.9 * width
        ]
        for a in others:
            for b in others:
                if a[:, 1].mean() >= u or b[:, 1].mean() <= u:
                    continue
                if not 0.6 < (u - a[:, 1].mean()) / (b[:, 1].mean() - u) < 1.65:
                    continue

                # Both intervening bays must close against the same side.
                def closed(s, e):
                    x, y = s[2]
                    r, t = e[1]
                    p = ends[ends[:, 1] < ends[:, 3]]
                    return np.any(
                        (abs(p[:, 0] - x) < 5)
                        & (abs(p[:, 1] - y) < 5)
                        & (abs(p[:, 2] - r) < 5)
                        & (abs(p[:, 3] - t) < 5)
                    )

                if not closed(a, q) or not closed(q, b):
                    continue
                # Convert line centers to pixel cells and include the lower return.
                boards = [recover(g, rail) + [0.5, 1] for rail in (a, q, b)]
                for board in boards:
                    yield unit(
                        g,
                        "shelf",
                        board,
                        "opposed shelf edges terminating on shared upright",
                    )
                yield from case(g, boards)
                return


def case(g, boards):
    """Call a shelving unit a bookcase only with upright contents in multiple bays."""
    a, q, b = boards
    span = np.ptp(q[:, 0])
    if np.ptp(a[:, 0]) < 0.78 * span or np.ptp(b[:, 0]) > 0.65 * span:
        return
    step = np.mean(b[:, 1]) - np.mean(q[:, 1])
    hits = 0
    for y in [q[2, 1], b[2, 1]]:
        roi = g[int(y - 0.68 * step) : int(y - 2), int(b[0, 0]) : int(b[1, 0])].astype(
            float
        )
        if min(roi.shape) < 5:
            return
        # Require several persistent vertical boundaries suggestive of spines.
        grad = abs(np.diff(roi, axis=1))
        hits += np.count_nonzero(grad.mean(0) > 13) >= 5
    if hits < 2:
        return
    # Fit a stepped enclosure around the recess below the wider boards.
    top = max(0, a[:, 1].mean() - step)
    bottom = min(len(g), b[2, 1] + step)
    outline = np.array(
        [
            [a[0, 0], top],
            [a[1, 0], top],
            [b[2, 0], bottom],
            [b[3, 0], bottom],
            [b[3, 0], q[2, 1]],
            [q[3, 0], q[3, 1]],
        ]
    )
    yield unit(
        g,
        "bookcase",
        outline,
        "stepped shelf enclosure with upright spines in adjacent bays",
    )


def reduced(gray):
    if min(gray.shape) < 10 or max(gray.shape) <= 160:
        return gray
    scale = 160 / max(gray.shape)
    return cv.resize(
        gray,
        dsize=(
            max(1, round(gray.shape[1] * scale)),
            max(1, round(gray.shape[0] * scale)),
        ),
        interpolation=cv.INTER_AREA,
    )


def detect(gray, image=None):
    gray = reduced(gray)
    if min(gray.shape) < 30:
        return []
    result = list(blinds(gray))
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_NONE).detect(gray)[0]
    if lines is not None:
        lines = lines.reshape(-1, 4)
        result.extend(frames(gray, lines))
        result.extend(shelves(gray, lines))
    return result


def trim(g, q):
    """Infer casing, drapes and the physical frame separately from the glass."""
    h, w = g.shape
    l, t = np.rint(q.min(0)).astype(int)
    r, b = np.rint(q.max(0)).astype(int)
    width, height = r - l, b - t
    if min(width, height) < 25 or t > 0.20 * h or b > 0.82 * h or min(l, w - r) < 8:
        return
    strip = g[t + 3 : b - 4].astype(float)
    profile = np.median(strip[:, l + 3 : r - 3], axis=0)
    middle = strip[:, l + 3 : r - 3]
    side = min(width // 3, l, w - r)
    left, right = strip[:, l - side : l], strip[:, r : r + side]
    base = np.median(profile)
    if base < max(np.median(left), np.median(right)) + 38:
        return
    # A mullion has a persistent thin minimum between brighter panes.
    k = int(np.argmin(profile[5:-5])) + 5
    x = l + 3 + k
    half = max(1, round(0.03 * width))
    flank = np.minimum(middle[:, k - 4], middle[:, k + 4])
    crossing = np.mean(middle[:, k] + 16 < flank)
    if crossing > 0.66 and profile[k] < base * 0.58:
        yield unit(
            g,
            "window_mullion",
            rect(x - half, t, x + half + 1, b - 2),
            "persistent narrow shadow between panes",
            crossing=float(crossing),
        )
    # Require a ledge below the opening with an independently measured lower return.
    edge = g[max(0, b - 5) : min(h, b + 9), l + 3 : r - 3].astype(float)
    profile = np.median(edge, axis=1)
    if len(profile) > 10:
        top = 1 + np.argmin(profile[1:6])
        below = np.diff(profile[top + 2 :])
        if len(below):
            bottom = top + 3 + int(np.argmin(below))
            contrast = profile[top:bottom].mean() - np.median(profile[bottom:])
            if (
                3 <= bottom - top <= 8
                and contrast > 12
                and profile[:top].mean() > profile[top:bottom].mean()
            ):
                yield unit(
                    g,
                    "window_sill",
                    rect(l, b - 5 + top, r, b - 5 + bottom),
                    "sill return beneath bright opening",
                    contrast=float(contrast),
                )
    # Fabric can hang as a dark paired border or a brighter folded strip.
    # Confirm sustained vertical folds and separation from the neighboring wall.
    for sign, start in [(-1, l), (1, r)]:
        span = max(10, min(round(width * 0.29), round(0.40 * height)))
        x = start + sign * np.arange(0, span + 5)
        if min(x) < 0 or max(x) >= w:
            continue
        band = strip[:, x[2:span]]
        wall = strip[:, x[span:]]
        dx = np.mean(abs(np.diff(band, axis=1)))
        dy = np.mean(abs(np.diff(band, axis=0)))
        dark = np.median(wall) - np.median(band)
        paired = max(np.median(left), np.median(right)) < base * 0.36
        dark_pair = (
            paired and dark > 2 and dx > 0.85 * dy and np.median(band) < 0.23 * base
        )
        bright = dx > 4 and dx > dy * 1.2 and -dark > 10 and paired
        if dark_pair or bright:
            start -= sign * int(bright) * 3
            a, c = sorted([start, x[span]])
            yield unit(
                g,
                "curtain",
                rect(a, 0 if t < 0.06 * h else t, c, b + span * 0.6),
                "vertical folds beside divided window",
                fold_contrast=float(dx),
            )


def order(rows, size, gray, image=None):
    """Reuse automatic aperture proposals without repeating the window search."""
    found = []
    for part, poly, _ in rows:
        if part.get("role") == "window":
            gray = reduced(gray)
            q = np.clip(np.asarray(poly) / size, 0, 1) * gray.shape[::-1]
            found.extend(trim(gray, q))
    if not found:
        return rows
    from .shape_search import insert_families

    return insert_families(rows, size, found, trace=isinstance(rows[0][2], dict))
