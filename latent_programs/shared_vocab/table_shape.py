"""Infer a close dining surface beneath projected place settings.

An ellipse alone offers weak evidence. Two independently measured rims
must agree in scale and foreshortening, or one oblique rim must be
surrounded by broad exposed support. Long cuts beyond the rims bound
the inferred plane. The dish measurements are evidence only.
"""

import cv2 as cv
import numpy as np

from . import dish_shape


def _seeds(gray):
    """Fit projected circles to convex contour envelopes."""
    sm = cv.GaussianBlur(gray, (3, 3), 0.75)
    seen = set()
    for level in (*range(45, 243, 28), -45, -95):
        m = (sm < level).astype("u1") if level > 0 else cv.Canny(sm, -level, -2 * level)
        for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            _, _, w, h = cv.boundingRect(c)
            if w < 21 or not 0.35 * w < h < 1.3 * w or len(c) > 8 * w:
                continue
            if level > 0 and cv.contourArea(c) < 0.34 * w * h:
                continue
            hull = cv.convexHull(c)
            if len(hull) < 8 or not 0.66 < cv.contourArea(hull) / (w * h) < 0.852:
                continue
            (u, v), (minor, major), angle = cv.fitEllipse(hull)
            cs, sn = np.cos(np.deg2rad(angle - 90)), np.sin(np.deg2rad(angle - 90))
            r = 0.5 * np.hypot(cs * major, sn * minor)
            if r < 10:
                continue
            k = major * minor / (4 * r * r)
            tilt = cs * sn * (major * major - minor * minor) / (4 * r * r)
            if not 0.42 < k < 1.075 or abs(tilt) > 0.26:
                continue
            dx, dy = hull[:, 0, :].T - [[u], [v]]
            e = np.mean(abs(np.hypot(dx, (dy - dx * tilt) / k) / r - 1))
            if e > 0.04:
                continue
            key = (round(u), round(v), round(r), round(k * r), round(tilt * r))
            if key in seen:
                continue
            seen.add(key)
            yield u, v, r, k, tilt, e


def _sample(gray, s):
    u, v, r, k, t, _ = np.array(s).T[:, :, None, None]
    delta = np.arange(64) * np.pi / 32
    radius = r * np.arange(1, 64)[None, :, None] / 40
    dx = radius * np.cos(delta)
    dy = k * radius * np.sin(delta) + t * dx
    xy = np.stack([u + dx, v + dy], -1)
    return (
        cv.remap(
            gray,
            xy.reshape(len(s), -1, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(xy.shape[:-1])
        .astype("f")
    )


def _radial(gray, s):
    """Measure rim contrast against both sides, and interior variation."""
    u, v, r, k, t, e = np.array(s).T
    a = _sample(gray, s)
    core = a[:, 1:30]
    lined = a[:, 32:45]
    width = a[:, 35:43]
    sector = (abs(np.diff(width, axis=1)).max(1) / 40).clip(0, 1).mean(1)
    angular = (abs(np.diff(core, axis=2)) / 16).clip(0, 1).mean((1, 2))
    radial = (abs(np.diff(core, axis=1)) / 16).clip(0, 1).mean((1, 2))
    diff = width[:, 0:2].mean(1) - width[:, -2:].mean(1)
    strength = (abs(diff) / 42).clip(0, 1).mean(1)
    polar = abs((diff / 42).clip(-1, 1).mean(1))
    rear_strength = (abs(diff[:, 32:]) / 42).clip(0, 1).mean(1)
    rim = lined.max(1)
    in1 = a[:, 20:29].mean(1)
    out1 = a[:, 47:54].mean(1)
    inner = ((rim - in1) / 50).clip(-1, 1).mean(1)
    outer = ((rim - out1) / 50).clip(-1, 1).mean(1)
    raised = ((rim - np.maximum(in1, out1)) / 43).clip(-1, 1).mean(1)
    uniform = rim.std(1) / 100
    flat = (abs(np.diff(a[:, 47:59], axis=1)) / 14).clip(0, 1).mean((1, 2))
    ss = (abs(np.diff(a[:, 47:59], axis=2)) / 19).clip(0, 1).mean((1, 2))
    theta = np.arange(64) * np.pi / 32
    dx = r[:, None] * np.cos(theta)
    xx = u[:, None] + dx
    yy = v[:, None] + t[:, None] * dx + r[:, None] * k[:, None] * np.sin(theta)
    visible = ((xx > 0) & (xx < gray.shape[1]) & (yy > 0) & (yy < len(gray))).mean(1)
    return np.array(
        [
            u,
            v,
            r,
            k,
            t,
            e,
            sector,
            angular,
            radial,
            strength,
            polar,
            rear_strength,
            inner,
            outer,
            raised,
            uniform,
            flat,
            ss,
            visible,
        ]
    ).T


def _project(rows):
    """Require separate settings with matching projection."""
    (
        u,
        v,
        r,
        k,
        t,
        e,
        sector,
        angular,
        radial,
        strength,
        polar,
        rear,
        inner,
        outer,
        raised,
        uniform,
        flat,
        ss,
        visible,
    ) = rows.T
    grade = (
        sector
        + angular
        + radial
        + strength
        + polar
        + rear
        + inner
        + outer
        + raised
        - uniform
        - flat
        - ss
        + visible
        - 20 * e
        + 0.01 * r
    )
    valid = (
        (visible > 0.80)
        & (angular > 0.12)
        & (radial > 0.10)
        & (strength > 0.40)
        & (sector > 0.30)
        & (polar > 0.28)
        & (e < 0.031)
        & (raised > -0.12)
        & (r >= 12)
    )
    ix = np.where(valid)[0]
    for j in ix:
        for l in ix:
            if j <= l:
                continue
            s = r[j] + r[l]
            x = abs(u[j] - u[l]) / s
            y = abs(v[j] - v[l]) / s
            if abs(k[j] - k[l]) > 0.24 or abs(t[j] - t[l]) > 0.26:
                continue
            if min(r[j], r[l]) < 0.35 * max(r[j], r[l]) or max(r[j], r[l]) < 15:
                continue
            if min(inner[j], inner[l]) < 0.05 or min(outer[j], outer[l]) < 0.24:
                continue
            if min(angular[j], angular[l]) < 0.17:
                continue
            val = grade[j] + grade[l] - 2 * abs(k[j] - k[l]) - abs(t[j] - t[l])
            if val < 9:
                continue
            # A vertical repetition can be a reflection in a toaster,
            # and a stack of dishes on a serving tray is ambiguous.
            if 0.9 < x < 2.1 and y < 0.33:
                yield val, [rows[j], rows[l]]


def _broad(gray, rows):
    """A single dish needs a smooth but measurable plane on all sides."""
    (
        u,
        v,
        r,
        k,
        t,
        e,
        sector,
        angular,
        radial,
        strength,
        _,
        rear,
        inner,
        _,
        _,
        _,
        _,
        _,
        visible,
    ) = rows.T
    h, w = gray.shape
    for j in np.where(
        (visible > 0.93)
        & (r > 22)
        & (k > 0.5)
        & (k < 0.88)
        & (e < 0.034)
        & (angular > 0.18)
        & (radial > 0.13)
        & (strength > 0.52)
        & (sector > 0.42)
        & (inner > 0.3)
        & (rear > 0.5)
    )[0]:
        f = cv.GaussianBlur(gray, (3, 3), 0.7)
        m = np.hypot(cv.Sobel(f, cv.CV_32F, 1, 0), cv.Sobel(f, cv.CV_32F, 0, 1))
        y, x = np.indices(gray.shape)
        dx, dy = x - u[j], y - v[j]
        valid = np.hypot(dx, (dy - dx * t[j]) / k[j]) > r[j] * 1.13
        if abs(t[j]) > 0.18 or not 0.28 * h < v[j] < 0.72 * h or r[j] > 0.40 * w:
            continue
        if valid.mean() < 0.50:
            continue
        if np.ptp(np.percentile(f[valid], [20, 80])) < 12:
            continue
        weight = np.minimum(m / 60, 1)
        xx = weight[valid]
        if xx.mean() > 0.325 or xx.mean() < 0.05:
            continue
        if (
            max(
                [
                    weight[a & valid].mean() if (a & valid).any() else 1
                    for a in [x < 0.18 * w, x > 0.8 * w, y < 0.2 * h, y > 0.8 * h]
                ]
            )
            > 0.46
        ):
            continue
        yield 8 + float(1 - xx.mean()), [rows[j]]


def _outline(gray, settings):
    """Trace an enclosing plane until long edges or missing surface support."""
    h, w = gray.shape
    x, y, r, k, t = np.asarray(settings).T
    # Trace out from each rim across the surrounding plane. Truncate
    # evidence on meeting an occluding edge or the frame. The maximum
    # distance is in projected radii, never an entire image by default.
    theta = np.arange(20) * np.pi / 10
    unit = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    g = cv.GaussianBlur(gray, (3, 3), 0.7)
    gy, gx = np.gradient(g.astype("f"))
    edge = np.hypot(cv.blur(gx, (5, 5)), cv.blur(gy, (5, 5)))
    points = []
    for u, v, rad, ratio, tilt in settings:
        vector = rad * unit @ np.array([[1, tilt], [0, ratio]])
        scales = np.linspace(1.22, 3.45, 27)
        rays = [u, v] + scales[:, None, None] * vector
        stops = cv.remap(edge, rays.astype("f"), None, cv.INTER_LINEAR) > 18
        outside = np.any((rays < 0) | (rays >= [w, h]), axis=2)
        hit = stops | outside
        hit[-1] = True
        for j, n in enumerate(hit.argmax(0)):
            points.append(np.clip(rays[n, j], 0, [w, h]))
    poly = cv.convexHull(np.array(points, "f"))[:, 0].astype(float)
    center = np.array([x.mean(), y.mean()])
    detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    lines = detector.detect(gray)[0]
    if lines is None:
        lines = np.empty((0, 4))
    for a, b in lines.reshape(-1, 2, 2):
        delta = b - a
        length = np.linalg.norm(delta)
        if length < 0.37 * min(w, h):
            continue
        n = np.array([-delta[1], delta[0]]) / length
        n *= np.sign((center - a) @ n)
        extent = r * np.hypot(n[0] + t * n[1], k * n[1])
        heights = (np.column_stack((x, y)) - a) @ n
        if np.any(heights < extent + 1):
            continue
        d = (poly - a) @ n
        if np.all(d >= 0):
            continue
        clipped = []
        for j, pt in enumerate(poly):
            if (d[j - 1] < 0) != (d[j] < 0):
                f = d[j - 1] / (d[j - 1] - d[j])
                clipped.append((1 - f) * poly[j - 1] + f * pt)
            if d[j] >= 0:
                clipped.append(pt)
        poly = np.asarray(clipped)
        if len(poly) < 3:
            return None
    for tolerance in np.arange(0.65, 7, 0.35):
        q = cv.approxPolyDP(poly.astype("f"), tolerance, True)[:, 0]
        if 3 <= len(q) <= 12:
            return q
    return None


def propose(gray):
    """Return a single supporting surface, independently of its contents."""
    s = list(_seeds(gray))
    if not s:
        return
    rows = _radial(gray, s)
    tests = list(_project(rows)) + list(_broad(gray, rows))
    if not tests:
        return
    value, settings = max(tests, key=lambda z: z[0])
    q = _outline(gray, [row[:5] for row in settings])
    if q is not None and cv.contourArea(q.astype("f")) >= 0.25 * gray.size:
        yield float(value), [("dining_table", q)]


def companion(gray, known):
    """Use a similar neighboring setting to verify a second raised lip."""
    anchors = list(_seeds(gray))
    if not anchors:
        return
    rows = _radial(gray, anchors)
    pair = max(_project(rows), key=lambda item: item[0], default=None)
    if pair is None:
        return
    score, settings = pair
    for row in settings:
        x, y, r, k, t, e = row[:6]
        inner, outer, raised = row[12:15]
        if inner < 0.63 or raised < 0.40 or outer < 0.35:
            continue
        if any(
            np.linalg.norm(q.mean(0) - [x, y]) < 0.72 * max(r, np.ptp(q[:, 0]) / 2)
            for q in known
        ):
            continue
        yield float(score), dish_shape._parts(gray, (x, y, r, t, k, e), 5)


def combined(gray):
    """Retain prior single-bowl fits and avoid repeated labels."""
    known = []
    for score, parts in dish_shape.combined(gray):
        known.append(parts[0][1])
        yield score, parts
    yield from companion(gray, known)
