"""Additional appliance hypotheses from stacked panes and linked controls.

Use unpadded gray working frames. All searches here are independent of the
older, more restrictive test for complete four-sided glass panels.
"""

import cv2 as cv
import numpy as np

from . import cookware_shape, oven_shape


def _panes(gray):
    """Candidate windows with a straight lower lip on the band above."""
    b = cv.GaussianBlur(gray, (3, 3), 0.53)
    seen = set()
    for k in (20, 28, 42, 52, 60, 75, 96, 118):
        for c in cv.findContours(
            cv.compare(b, k, cv.CMP_LT), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                w < 17
                or x < 1
                or x + w >= gray.shape[1]
                or y < 0.35 * w
                or y + h >= len(gray)
                or h < 7
                or not 0.29 <= h / w <= 1.04
            ):
                continue
            if (x, y, w, h) in seen or cv.contourArea(c) < 0.65 * (w - 1) * (h - 1):
                continue
            seen.add((x, y, w, h))
            p = max(2, int(w * 0.1))
            col = gray[:, x + p : x + w - p].astype(float)
            core = col[y + 1 : y + 1 + round(0.5 * h)]
            if core.mean() > 95 or core.std() > 26:
                continue
            if (
                col[y - 4 : y].mean(1).max() - core.mean() < 38
                or np.mean(col[y - 3 : y].max(0) - core.mean(0) > 25) < 0.66
            ):
                continue
            yield x, y, w, h, col


def _double(gray, x, y, w, h, col):
    """Two similar panes. Both need a wider, textured handle band above."""
    if y + h + max(6, 0.32 * w) >= len(gray) or not 0.30 * w < h <= 0.68 * w:
        return
    m = col.mean(1)
    pane = col[y + 1 : y + h - 1]
    if pane.std() > 16:
        return
    for start in range(
        y + h + max(4, round(0.21 * w)),
        min(y + h + round(0.62 * w), len(gray) - round(h * 0.5)),
    ):
        upper = col[y + h - (start - y) : y]
        middle = col[y + h : start]
        if len(upper) != len(middle) or len(upper) < 3:
            continue
        lower = col[start : start + round(0.6 * h)]
        if abs(lower.mean() - pane.mean()) > 17 or lower.std() > 18:
            continue
        if (
            min(
                m[y - 3 : y].max(),
                m[y + h - 1 : y + h + 3].max(),
                m[start - 3 : start].max(),
            )
            - max(pane.mean(), lower.mean())
            < 41
        ):
            continue
        if (
            min(upper.mean(), middle.mean()) - pane.mean() < 32
            or abs(upper.mean() - middle.mean()) > 32
        ):
            continue
        if any(
            strip.std(1).mean() < 18 or np.diff(strip.mean(1)).std() < 17
            for strip in (upper, middle)
        ):
            continue
        return start


def _bands(gray):
    """Other horizontal openings. Reuse the same boundaries across levels."""
    b = cv.GaussianBlur(gray, (3, 3), 0.53)
    seen = set()
    for level in range(20, 200, 8):
        for c in cv.findContours(
            cv.compare(b, level, cv.CMP_LT), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                w < 14
                or x < 1
                or x + w >= gray.shape[1]
                or y < 2
                or y + h >= len(gray)
                or h < 5
                or not 0.12 <= h / w <= 0.9
                or (x, y, w, h) in seen
            ):
                continue
            fill = cv.contourArea(c) / ((w - 1) * (h - 1))
            if fill < 0.68:
                continue
            seen.add((x, y, w, h))
            yield x, y, w, h, level, fill


def _triple(x, y, w, bands):
    """A narrow inset between a larger housing and the occluded door.

    The stove surface can be offset from the front edge by perspective.
    """
    for a, b, c, d, lev, _ in bands:
        if lev > 70 or not (
            0.43 * w <= c <= w * 1.2
            and 0.12 * c <= d <= 0.4 * c
            and abs(x + w / 2 - a - c / 2) <= 0.4 * w
            and 0.08 * w <= y - b - d <= 0.39 * w
            and y - b <= 0.65 * w
        ):
            continue
        for ax, ay, aw, ah, threshold, s in bands:
            if threshold < 65 or s < 0.81:
                continue
            if (
                0.75 * c <= aw <= 1.6 * c
                and 0.37 * aw < ah < 0.9 * aw
                and abs(a + c * 0.5 - ax - aw * 0.5) < 0.21 * aw
                and 0.16 * aw < b - ay - ah < 0.75 * aw
            ):
                return a, b, c, d


def _stack(gray):
    def box(x, y, w, h):
        return np.clip(
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], 0, gray.shape[::-1]
        )

    bands = None
    for x, y, w, h, col in sorted(_panes(gray), key=lambda item: -item[2]):
        second = _double(gray, x, y, w, h, col)
        if second is not None:
            pitch = second - y
            margin = (pitch - h) / 2
            shell = box(
                x - 0.10 * w, y - 1.6 * margin, 1.2 * w, 2 * pitch + 0.6 * margin
            )
            items = [("oven", shell)]
            for v in (y, second):
                items.extend(
                    [
                        ("oven_door", box(x - 0.05 * w, v - margin, 1.1 * w, pitch)),
                        ("oven_window", box(x, v, w, h), len(items)),
                    ]
                )
            yield (
                1 - abs(col[y : y + h].mean() - col[second : second + h].mean()) / 255,
                items,
            )
        if h < 0.45 * w:
            continue
        if bands is None:
            bands = list(_bands(gray))
        top = _triple(x, y, w, bands)
        if top is not None:
            a, b, c, _d = top
            # Follow only the continuous part of the glazing down to the first occluder.
            near = col[y + 1 : y + 1 + round(0.5 * h)]
            stop = np.flatnonzero(col[y + 1 : y + h].std(1) > near.std() + 22)
            depth = int(stop[0]) + 1 if len(stop) else h
            if depth < 0.32 * w:
                continue
            end = y + h
            shell = np.array(
                [[a, b], [a + c, b], [x + w, y], [x + w, end], [x, end], [x, y]]
            )
            yield (
                1 - near.std() / 255,
                [
                    ("oven", shell),
                    ("oven_door", box(x, y, w, h)),
                    ("oven_window", box(x + 0.05 * w, y, 0.9 * w, depth), 1),
                ],
            )


def _drawer(gray, parts):
    """Use the knob pitch to rectify a section under an existing control row."""
    centers = np.array([p.mean(0) for _, p in parts[1:]])
    axis = (centers[-1] - centers[0]) / (len(centers) - 1)
    mid = centers.mean(0)
    if axis[0] < 2:
        return

    def project(u, v):
        return (
            mid
            + np.asarray(u)[..., None] * axis
            + np.asarray(v)[..., None] * [0.0, axis[0]]
        )

    u, v = np.meshgrid(np.linspace(-1.6, 1.6, 31), np.arange(41) / 10)
    points = project(u, v)
    scan = cv.remap(
        gray,
        (points - 0.5).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype(float)
    m = scan.mean(1)
    # Bright drawer or narrow horizontal handle flanked by darker seams.
    start = 8 + np.argmax(m[11:22] - m[7:18]) + 1
    end = start + 5 + np.argmax(m[start + 3 : 37] - m[start + 7 : 41])
    if m[start + 2] - m[start - 2] < 32 or m[end - 2] - m[end + 2] < 30:
        return
    if (
        scan[start - 2].std() > 20
        or scan[start + 2].std() > 20
        or (points[end, :, 1] >= len(gray)).any()
    ):
        return
    width = max(len(centers) * 0.55, np.ptp(parts[0][1][:, 0]) / (2 * axis[0]))
    top, bottom = start * 0.1, end * 0.1
    if bottom - top < 0.8:
        bottom = top + 2 * width

    def panel(top, bottom):
        return np.clip(
            project([-width, width, width, -width], [top, top, bottom, bottom]),
            0,
            gray.shape[::-1],
        )

    door = panel(top, bottom)
    # Expose the enclosing rails beside the door, measured in knob pitch.
    width += 0.6
    shell = panel(-1.5, bottom)
    # Recover the cooktop depth from a receding side beside an oblique lip.
    if abs(axis[1]) > 0.25 * axis[0]:
        lines = cv.createLineSegmentDetector().detect(gray)[0]
        if lines is not None:
            side = -1 if axis[1] < 0 else 1
            base = project(side * width, -1)
            best = 0
            for line in lines.reshape(-1, 2, 2):
                front, rear = sorted(line, key=lambda xy: -xy[1])
                offset = rear - front
                dist = np.linalg.norm(front - base)
                if (
                    dist > 2 * axis[0]
                    or not 0.45 < side * offset[0] / max(1, -offset[1]) < 2
                ):
                    continue
                length = np.linalg.norm(offset)
                if not 2 * axis[0] < length < 5 * axis[0] or length - dist <= best:
                    continue
                best = length - dist
                corners = shell[[0, 1, 2, 3] if side < 0 else [1, 0, 3, 2]]
                _, b, c, d = corners
                shell_new = np.clip(
                    [rear, b + offset, b, c, d, d + offset], 0, gray.shape[::-1]
                )
            if best:
                shell = shell_new
    return [
        ("oven", shell),
        ("oven_door", door),
        parts[0],
        *[(name, q, 2) for name, q in parts[1:]],
    ]


def panels(gray):
    """Retain the independent control panel if a complete front is uncertain."""
    for score, parts in cookware_shape.propose(gray):
        if _drawer(gray, parts) is None:
            yield score, parts


def propose(gray):
    for score, parts in cookware_shape.propose(gray):
        family = _drawer(gray, parts)
        if family:
            yield score, family
    yield from _stack(gray)


def ovens(gray):
    seen = []
    for options in (oven_shape.propose(gray), propose(gray)):
        for score, parts in options:
            q = parts[0][1]
            center = q.mean(0)
            if any(
                cv.pointPolygonTest(old.astype("f"), tuple(center), False) >= 0
                or cv.pointPolygonTest(q.astype("f"), tuple(old.mean(0)), False) >= 0
                for old in seen
            ):
                continue
            seen.append(q)
            yield score, parts
