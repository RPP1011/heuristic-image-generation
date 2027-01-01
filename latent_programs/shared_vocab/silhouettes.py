"""Independent shape hypotheses from one luminance image. No catalogs or color labels."""

from itertools import pairwise

import cv2
import numpy as np


def contours(gray):
    """Sweep both contrast polarities. Keep the changing boundaries, discard intensity."""
    h, w = gray.shape
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0.7)
    for image in [smoothed, 255 - smoothed]:
        for level in range(16, 250, 12):
            seeds = (image < level).astype("u1")
            for radius in (0, 1, 2):
                mask = seeds
                if radius:
                    size = radius * 2 + 1
                    mask = cv2.morphologyEx(
                        seeds,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
                    )
                for path in cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )[0]:
                    x, y, a, b = cv2.boundingRect(path)
                    if (
                        min(a, b) < 10
                        or not 0.018 * h * w < a * b < 0.85 * h * w
                        or cv2.contourArea(path) < 0.009 * h * w
                    ):
                        continue
                    if b < h * 0.2 or not 0.22 < a / b < 1.65:
                        continue
                    local = np.zeros((b, a), "u1")
                    cv2.drawContours(local, [path], -1, 1, -1, offset=(-x, -y))
                    yield (x, y, a, b), local, (level, radius)


def profile(mask, n):
    """Cross sections as a fraction of height, independent of aspect and scale."""
    y, x = np.nonzero(mask)
    groups = np.minimum(n - 1, y * n // len(mask))
    counts = np.bincount(groups, minlength=n)
    bins = np.bincount(np.arange(len(mask)) * n // len(mask), minlength=n)
    left = np.full(n, mask.shape[1])
    right = np.zeros(n, int)
    np.minimum.at(left, groups, x)
    np.maximum.at(right, groups, x)
    mid = np.bincount(groups, x, minlength=n) / np.maximum(1, counts)
    return mid, right - left, counts / bins


def side_chair(box, mask, shape):
    """Sloping narrow back, widening seat and recessed support below the seat."""
    x, y, w, h = box
    if min(x, y) < 2 or not 0.72 < w / h < 1.6 or w < 0.16 * shape[1]:
        return False
    mid, width, fill = profile(mask, 6)
    mid, width, fill = mid / w, width / w, fill / w
    if mid[0] > 0.5:
        mid = 1 - mid
    return bool(
        mid[0] < 0.29
        and min(np.diff(mid[:3])) > 0.055
        and mid[2] - mid[0] > 0.16
        and mid[4] - mid[0] > 0.22
        and mid[5] < mid[4]
        and max(width[:2]) < 0.59
        and max(width[3:5]) > 0.74
        and max(fill[:2]) < 0.48
        and max(fill[3:5]) > 0.47
        and fill[5] < 0.8 * max(fill[2:5])
    )


def figure(box, mask, shape):
    """Allow a sloping spine, require a neck and a body that narrows at the feet."""
    x, _y, w, h = box
    if h < 0.36 * shape[0] or not 0.24 < w / h < 0.7 or x < 2 or x + w > shape[1] - 2:
        return False
    mid, _, fills = profile(mask, 10)
    mid, fills = mid / h, fills / h
    top = fills[:2].mean()
    body = fills[2:6].mean()
    feet = fills[-2:].mean()
    if not (
        0.06 < top < 0.22
        and 0.15 < body < 0.36
        and 0.2 < top / body < 0.87
        and 0.2 < feet / body < 0.75
    ):
        return False
    if (
        max(abs(np.diff(mid))) > 0.14
        or np.ptp(mid[2:6]) > 0.14
        or abs(mid[0] - mid[3]) > 0.14
    ):
        return False
    # Reject solid trapezoids, flared openings and disjoint steps.
    contour = max(
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    area = cv2.contourArea(cv2.convexHull(contour))
    return bool(
        area
        and 0.51 < cv2.contourArea(contour) / area < 0.8
        and fills[3:6].min() > 0.55 * body
        and fills[-2:].max() < 0.26
        and fills[6] < 1.36 * body
        and max(fills[:2]) < body
    )


def stable(proposals):
    """Suppress accidental silhouettes that survive only one cut."""
    remaining = sorted(proposals, key=lambda p: -p[1].size)
    while remaining:
        box, mask, _ = remaining[0]
        x, y, w, h = box
        matched = []
        other = []
        for item in remaining:
            (a, b, u, v), _, _ = item
            overlap = max(0, min(a + u, x + w) - max(x, a)) * max(
                0, min(b + v, y + h) - max(y, b)
            )
            (matched if overlap > 0.72 * max(u * v, w * h) else other).append(item)
        remaining = other
        if len({m[2] for m in matched}) >= 3:
            box, mask, _ = matched[len(matched) // 2]
            yield box, mask, len(matched)


def section(line):
    gradient = np.diff(line.astype("f"))
    mag = np.abs(gradient)
    peaks = np.flatnonzero(
        (mag > 6) & (mag == cv2.dilate(mag[None], np.ones((1, 5), "u1"))[0])
    )
    return np.array(
        [
            ((a + b + 1) * 0.5, b - a, gradient[a] > 0)
            for a, b in pairwise(peaks)
            if 3 <= b - a <= len(line) * 0.13 and gradient[a] * gradient[b] < 0
        ],
        float,
    ).reshape(-1, 3)


def fan(gray):
    """Trace at least three repeated slats. Perspective should contract the spacing."""
    h, w = gray.shape
    edges = cv2.GaussianBlur(gray, (3, 3), 0.8)
    rows = np.arange(2, h - 2, 2)
    runs = [section(edges[i]) for i in rows]
    best = None
    for j in range(0, len(rows), 2):
        for polarity in [0, 1]:
            centers = runs[j][runs[j][:, 2] == polarity]
            for i in range(len(centers) - 2):
                x, d, _ = centers[i : i + 3].T
                pitch = np.diff(x)
                if (
                    not 0.2 * w < np.ptp(x) < 0.66 * w
                    or np.ptp(pitch) > 0.25 * pitch.mean()
                ):
                    continue
                if d.max() > d.min() * 1.4 or not 0.2 < d.mean() / pitch.mean() < 0.65:
                    continue
                matches = [(rows[j], x)]
                for step in [-1, 1]:
                    pos = x
                    misses = 0
                    for k in range(j + step, len(rows) if step == 1 else -1, step):
                        links = runs[k][runs[k][:, 2] == polarity]
                        if not len(links):
                            break
                        near = links[abs(pos[:, None] - links[:, 0]).argmin(1)]
                        if (
                            np.max(abs(near[:, 0] - pos)) > d.mean() * 0.5
                            or np.max(abs(near[:, 1] - d)) > d.mean() * 0.42
                        ):
                            misses += 1
                            if misses > 1:
                                break
                            continue
                        pos = near[:, 0]
                        matches.append((rows[k], pos))
                yy = np.array([r[0] for r in matches])
                xx = np.array([r[1] for r in matches])
                if np.ptp(yy) < max(0.26 * h, 0.6 * np.ptp(x)):
                    continue
                tilt, base = np.polyfit(yy, xx, 1)
                error = np.std(tilt * yy[:, None] + base - xx)
                if error > 0.18 * d.mean() or not np.all(np.diff(tilt) < -0.025):
                    continue
                if best is None or len(matches) > best[0]:
                    best = (
                        len(matches),
                        base,
                        tilt,
                        d.mean(),
                        yy.min(),
                        yy.max(),
                        polarity,
                    )
    if best is None:
        return []
    _, base, tilt, diam, top, bottom, sign = best
    # Extend a measured run only to further lines with aligned edges.
    slats = []
    for n in range(-5, 7):
        a = base[0] + n * (base[-1] - base[0]) / 2
        b = tilt[0] + n * (tilt[-1] - tilt[0]) / 2
        if 0 <= n < 3:
            a, b = base[n], tilt[n]
        pairs = []
        for y, run in zip(rows, runs, strict=True):
            for mid, width, polarity in run:
                if (
                    polarity == sign
                    and abs(mid - (a + b * y)) < 0.6 * diam
                    and abs(width - diam) < 0.45 * diam
                ):
                    pairs.append((y, mid, width))
                    break
        if len(pairs) < 0.12 * (bottom - top):
            continue
        y, m, d = np.array(pairs).T
        b, a = np.polyfit(y, m, 1)
        l, r = np.min(y), np.max(y)
        p, q = a + l * b, a + r * b
        t = d.mean() * 0.5
        slats.append(np.array([[p - t, l], [p + t, l], [q + t, r], [q - t, r]]))
    return slats if len(slats) >= 3 else []


def gaps(g):
    """Triples of narrow, enclosed gaps with regular spacing under a common slope."""
    h, w = g.shape
    for level in range(22, 245, 10):
        for sign in [1, -1]:
            mask = g < level if sign == 1 else g > level
            paths = cv2.findContours(
                mask.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            pts = []
            for path in paths:
                x, y, a, b = cv2.boundingRect(path)
                if not (
                    2 <= a <= w * 0.09
                    and max(4, a * 1.15) <= b < min(h * 0.38, a * 5.5)
                    and x >= 2
                    and y >= 4
                    and x + a < w - 2
                    and y + b < h - 1
                ):
                    continue
                if mask[y : y + b, x : x + a].mean() < 0.53:
                    continue
                pts.append([x + a * 0.5, y, a, b])
            if len(pts) < 3:
                continue
            ar = np.array(pts)
            ar = ar[ar[:, 0].argsort()]
            for ind, (x, y, a, b) in enumerate(ar):
                ok = ar[
                    (ar[:, 0] > x + a)
                    & (ar[:, 0] < x + 5.8 * a)
                    & (abs(ar[:, 1] - y) < b * 1.3)
                    & (abs(ar[:, 3] - b) < b * 0.55)
                    & (abs(ar[:, 2] - a) < a * 0.55)
                ]
                for q, r in pairwise(ok):
                    m = np.array([ar[ind], q, r])
                    X, Y, A, _B = m.T
                    diff = np.diff(X)
                    if (
                        min(diff) < max(3, A.mean() * 1.18)
                        or np.ptp(diff) > diff.mean() * 0.38
                        or np.ptp(np.diff(Y)) > max(1.8, 0.35 * b)
                        or np.ptp(Y) > np.ptp(X) * 0.65
                    ):
                        continue
                    if np.ptp(X) < w * 0.045 or np.ptp(X) > w * 0.33:
                        continue
                    yield sign, m


def caps(im):
    g = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.7)
    grad = cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    for sign, gaps1 in gaps(im):
        X, Y, A, B = gaps1.T
        pitch = (X[-1] - X[0]) / 2
        if abs(np.polyfit(X, Y, 1)[0]) > 0.52:
            continue
        mid = X.mean()
        x = np.arange(round(mid - 2.5 * pitch), round(mid + 2.5 * pitch) + 1)
        if min(x) < 0 or max(x) >= im.shape[1]:
            continue
        rel = (x - mid) / pitch
        base = np.polyval(np.polyfit(X, Y, 1), x)
        yy = np.arange(1, round(3.5 * pitch))
        z = base[None, :] - yy[:, None]
        if z.min() < 0:
            continue
        gx = sign * grad[z.round().astype(int), x]
        j = gx.argmax(0)
        peaks = gx[j, np.arange(len(x))]
        top = z[j, np.arange(len(x))]
        good = peaks > 6
        if good.mean() < 0.6:
            continue
        poly = np.polyfit(rel[good], top[good], 2)
        a, b, _c = poly / pitch
        height = Y.mean() - poly[2]
        err = abs(top - np.polyval(poly, rel)) / pitch
        rate = np.mean(good & (err < 0.44))
        # A row of windows also has openings and a lintel. Require the
        # gaps to terminate together on a continuous occluding surface.
        if B.mean() < 0.85 * pitch:
            continue
        occlusion = np.polyfit(X, Y + B, 1)
        if np.max(abs(np.polyval(occlusion, X) - Y - B)) > 0.22 * pitch:
            continue
        ends = (Y + B).astype(int)
        columns = X.round().astype(int)
        if np.min(sign * (g[ends, columns] - g[ends - 2, columns])) < 12:
            continue
        line = np.polyval(occlusion, x) + pitch
        if max(line) >= len(g) - 1 or min(line) < 1:
            continue
        if np.mean(abs(grad[line.round().astype(int), x])) > 5:
            continue
        # Confirm an arched, continuous rail above the three openings.
        if not (
            0.02 < a < 0.28
            and abs(b) < 0.5
            and 0.75 < height / pitch < 3
            and rate >= 0.72
        ):
            continue
        t = np.linspace(-2.5, 2.5, 7)
        xx = mid + t * pitch
        arch = np.column_stack((xx, np.polyval(poly, t)))
        seam = np.polyfit(X, Y, 1)
        if min(np.polyval(seam, xx) - arch[:, 1]) < 0.25 * pitch:
            continue
        rail = np.vstack(
            [arch, [xx[-1], np.polyval(seam, xx[-1])], [xx[0], np.polyval(seam, xx[0])]]
        )
        bars = []
        for j in range(4):
            center = mid + pitch * (j - 1.5)
            start = np.polyval(seam, center)
            height = np.mean(B[max(0, j - 1) : j + 1])
            half = max(0.12 * pitch, (pitch - A.mean()) * 0.5)
            bars.append(
                np.array(
                    [
                        [center - half, start],
                        [center + half, start],
                        [center + half, start + height],
                        [center - half, start + height],
                    ]
                )
            )
        yield rate, rail, bars


def padded(gray):
    """Find a side panel under a sloping double seam, without testing for an occupant."""
    from .room_rules import components, grow

    log = cv2.GaussianBlur(64 * np.log(gray.astype("f") + 8), (7, 7), 1.5)
    dx = cv2.Sobel(log, cv2.CV_32F, 1, 0) / 8
    dy = cv2.Sobel(log, cv2.CV_32F, 0, 1) / 8
    smooth = grow(grow(np.hypot(dx, dy) < 3, -2), 3)
    for points in components(smooth, gray.size * 0.036):
        _x, y, w, h = cv2.boundingRect(points)
        if y < 0.4 * len(gray) or w < 0.19 * gray.shape[1] or not 0.9 < w / h < 2.7:
            continue
        hull = cv2.convexHull(points).reshape(-1, 2)
        for a, b in pairwise(np.vstack([hull, hull[0]])):
            u, v = b - a
            if abs(u) < 0.4 * w or abs(v) < 0.3 * h or max(a[1], b[1]) > y + 0.86 * h:
                continue
            if a[0] > b[0]:
                a, b = b, a
            length = np.linalg.norm(b - a)
            direction = (b - a) / length
            normal = np.array([direction[1], -direction[0]])
            along = a + (b - a) * np.linspace(0.03, 0.97, 60)[:, None]
            shifts = np.arange(-0.06 * length, 0.4 * length)
            xy = (along[None] + shifts[:, None, None] * normal).astype("f")
            signal = cv2.remap(
                dx * normal[0] + dy * normal[1], xy, None, cv2.INTER_LINEAR
            )
            response = np.median(signal, axis=1)
            first = np.flatnonzero(abs(shifts) < 0.055 * length)
            near = first[np.argmax(abs(response[first]))]
            other = np.flatnonzero((shifts > 0.13 * length) & (shifts < 0.38 * length))
            if abs(response[near]) < 3.5 or not len(other):
                continue
            far = other[np.argmin(np.sign(response[near]) * response[other])]
            if response[near] * response[far] > -12:
                continue
            # Only extrapolate the panel under the supported length of the rail.
            seen = np.flatnonzero(np.sign(response[far]) * signal[far] > 3)
            if len(seen) < 22 or length > 1.4 * h:
                continue
            p, q = along[seen[0]], along[seen[-1]]
            rail = np.array(
                [
                    a + normal * shifts[near],
                    b + normal * shifts[near],
                    q + normal * shifts[far],
                    p + normal * shifts[far],
                ]
            )
            return (
                points,
                rail,
                {
                    "edge_support": len(seen),
                    "separation": round(float(shifts[far] - shifts[near]), 1),
                },
            )
    return None


def chairs(gray, large, regions, items, scale, stats):
    """No person proposals, masks or scores enter any of the chair tests."""
    from .room_rules import polygon

    panel = padded(large)
    stats["padded_panel"] = panel is not None
    if panel is not None:
        points, rail, metrics = panel
        chair = items.add(
            "chair",
            "leather",
            polygon(np.vstack([points, rail]).astype("f"), True),
            "sloping side with double seam",
            **metrics,
        )
        items.add("armrest", "hide", rail, "opposed seam edges", chair)
    slats = fan(gray)
    stats["slats"] = len(slats)
    root = None
    for slat in slats:
        if root is None:
            root = items.add(
                "chair",
                "wood",
                slat * scale,
                "convergent backrest slats",
                count=len(slats),
            )
        else:
            items.add("chair_slat", "wood", slat * scale, "paired slat edges", root)
    if not slats:
        best = max(caps(gray), key=lambda item: item[0], default=None)
        if best is not None:
            rate, rail, bars = best
            root = items.add(
                "chair",
                "wood",
                rail * scale,
                "arched rail above repeated gaps",
                support=round(float(rate), 3),
            )
            if root is not None:
                for bar in bars:
                    items.add(
                        "chair_slat",
                        "wood",
                        bar * scale,
                        "gap boundary under rail",
                        root,
                    )
                stats["slats"] = len(bars)
    sides = [r for r in regions if side_chair(*r[:2], gray.shape)]
    stats["side_profiles"] = len(sides)
    for (x, y, w, h), mask, n in stable(sides):
        if n < 5:
            continue
        yy, xx = np.nonzero(mask)
        points = np.column_stack([x + xx, y + yy]).astype("i4")
        split = yy < 0.43 * h
        lower = polygon(points[~split])
        back = polygon(points[split])
        root = items.add(
            "chair",
            "frame",
            lower * scale,
            "back flares to seat over recessed support",
            variants=n,
        )
        if root is not None:
            items.add("chair_back", "fabric", back * scale, "sloping backrest", root)


def people(gray, regions, items, scale, stats):
    from .figures import articulated, stance
    from .room_rules import polygon

    candidates = [r for r in regions if figure(*r[:2], gray.shape)]
    stats["body_profiles"] = len(candidates)
    boxes = []
    for (x, y, w, h), mask, n in stable(candidates):
        yy, xx = np.nonzero(mask)
        points = np.column_stack([x + xx, y + yy]).astype("i4")
        outline = polygon(points)
        root = items.add(
            "person",
            "fabric",
            outline * scale,
            "narrow head, torso and tapering stance",
            variants=n,
        )
        boxes.append((x, y, w, h))
        # A profile can terminate at a contrast change in the clothing.
        # Check for a second, attached shape below it while there is room.
        if root is not None and y + 1.5 * h <= len(gray):
            d = h / 4
            support, legs, sides = stance(
                gray, np.median(xx[yy < h * 0.25]) + x, y + 0.55 * d, d
            )
            if support > 0.28 and min(sides) > 0.2:
                for leg in legs:
                    items.add(
                        "leg",
                        "navy",
                        leg * scale,
                        "paired leg edges",
                        root,
                        support=round(float(support), 3),
                    )
    for body, head, legs, metrics in articulated(gray, stats):
        a, b = head.mean(0)
        if any(x <= a < x + w and y <= b < y + h * 0.4 for x, y, w, h in boxes):
            continue
        root = items.add(
            "person", "fabric", body * scale, "paired shoulders below crown", **metrics
        )
        if root is not None:
            items.add(
                "person_head", "skin", head * scale, "head aligned with torso", root
            )
            for leg in legs:
                items.add("leg", "navy", leg * scale, "paired leg edges", root)


def detect(native, items, *, baseline=False):
    """Two independent searches share only a pyramid and unlabeled contours."""
    longest = max(native.shape)
    small = cv2.resize(
        native,
        None,
        fx=160 / longest,
        fy=160 / longest,
        interpolation=cv2.INTER_AREA if longest >= 160 else cv2.INTER_LINEAR,
    )
    large = cv2.resize(
        native,
        tuple(items.size),
        interpolation=cv2.INTER_LINEAR if longest < 640 else cv2.INTER_AREA,
    )
    regions = list(contours(small))
    stats = {"contours": len(regions)}
    scale = items.size / small.shape[1::-1]
    first = len(items.rows)
    chairs(small, large, regions, items, scale, stats)
    people(small, regions, items, scale, stats)
    from .shape_search import refine

    if not baseline:
        refine(small, items, first, stats)
    # A successful geometric test still admits lookalikes in unrelated scenes.
    # Keep that limitation in the evidence index and out of the compact code.
    for _, _, trace in items.rows[first:]:
        trace["uncertain"] = True
    return stats
