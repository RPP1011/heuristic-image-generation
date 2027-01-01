"""Experimental geometric proposals for remote controls on grayscale frames.

One branch measures four distinct repeated controls and a case. A second
branch handles distant, unresolved keypads by testing for a two-axis lattice
offset towards one end of a longer strip of detail. These rules have narrow
coverage and do not distinguish every kind of handheld electronic device.
"""

import cv2 as cv
import numpy as np


def _controls(g):
    """Group compact enclosed contours at a shared brightness level.

    Each row stores center, major/minor diameters, axis angle in radians,
    and winding sign. Buttons in a group must all have the same polarity.
    """
    h, w = g.shape
    im = cv.GaussianBlur(g, (3, 3), 0.5)
    for t in range(18, 246, 18):
        curves = cv.findContours(
            (im < t).astype("u1"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]
        buttons = []
        for q in curves:
            x, y, a, b = cv.boundingRect(q)
            if (
                min(a, b) < 4
                or max(a, b) > 33
                or max(a, b) < 6
                or x == 0
                or y == 0
                or x + a == w
                or y + b == h
            ):
                continue
            area = cv.contourArea(q, oriented=True)
            if abs(area) < 0.42 * a * b:
                continue
            (u, v), (m, n), angle = cv.minAreaRect(q)
            if n > m:
                m, n, angle = n, m, angle - 90
            if n < 2.5 or n * 4.5 < m or abs(area) < 0.70 * m * n:
                continue
            buttons.append([u, v, m, n, np.deg2rad(angle), np.sign(area)])
        if len(buttons) >= 4:
            yield np.array(buttons)


def _crosses(g):
    """Intersect two perpendicular pairs of controls with a common midpoint."""
    for buttons in _controls(g):
        uv = buttons[:, :2]
        length, width, _theta, pol = buttons[:, 2:].T
        # Dense text or mesh creates an explosion of accidental pairs.
        if len(buttons) > 45:
            continue
        i, j = np.triu_indices(len(buttons), k=1)
        near = (
            (pol[i] == pol[j])
            & (abs(length[i] - length[j]) < 0.25 * (length[i] + length[j]))
            & (abs(width[i] - width[j]) < 0.24 * (width[i] + width[j]))
        )
        i, j = i[near], j[near]
        delta = uv[i] - uv[j]
        distance = np.linalg.norm(delta, axis=1)
        keep = (distance > 0.46 * (length[i] + length[j])) & (
            distance < 3 * (length[i] + length[j])
        )
        i, j = i[keep], j[keep]
        delta = delta[keep]
        distance = distance[keep]
        if len(i) < 2 or len(i) > 125:
            continue
        center = 0.5 * (uv[i] + uv[j])
        u = delta / distance[:, None]
        p, q = np.where(
            (distance[:, None] >= distance[None, :])
            & (distance[:, None] < 2.25 * distance[None, :])
            & (abs(u @ u.T) < 0.22)
            & (pol[i, None] == pol[i][None, :])
        )
        if not len(p):
            continue
        valid = np.linalg.norm(center[p] - center[q], axis=1) < 0.14 * distance[q]
        for a, b in zip(p[valid], q[valid]):
            idx = [i[a], j[a], i[b], j[b]]
            if len(set(idx)) < 4:
                continue
            if max(length[idx]) > 1.45 * min(length[idx]) or max(
                width[idx]
            ) > 1.65 * min(width[idx]):
                continue
            ctr = (center[a] + center[b]) * 0.5
            if (
                (np.linalg.norm(uv - ctr, axis=1) < distance[a] * 0.77)
                & (pol == pol[i[a]])
            ).sum() > 6:
                continue
            yield ctr, u[a], distance[a], distance[b], buttons[idx]


def _cases(g):
    """Elongated, rectangular shells with axis angle in OpenCV degrees."""
    a = cv.GaussianBlur(g, (3, 3), 0.4)
    for t in range(10, 245, 10):
        mask = (a < t).astype("u1")
        cc = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]
        for q in cc:
            if len(q) < 8:
                continue
            (x, y), (w, h), theta = cv.minAreaRect(q)
            if w > h:
                w, h = h, w
                theta = (theta + 90) % 180
            if w <= 1.5:
                continue
            area = cv.contourArea(q, oriented=True)
            if h >= 24 and 1.5 * w < h < 5 * w and abs(area) > 0.75 * w * h:
                yield np.array([x, y, w, h, theta])


def _capsule_case(gray, C, U, W, b):
    """Fit the casing when a complete outer contour is unavailable.

    C is the control center. U is a unit vector along the longer control
    pair. All distances are relative to W, the lateral pair spacing.
    """
    # Four parallel oblongs. Measure both long sides of the casing, allowing
    # their support to terminate at the edge of a cropped frame.
    if (
        min(b[:, 2] / b[:, 3]) < 2
        or max(abs(np.sin(b[:, 4] - np.arctan2(U[1], U[0])))) > 0.25
    ):
        return
    V = np.array([-U[1], U[0]])
    axial = np.arange(-4, 4.01, 0.1)
    across = np.arange(0.7, 1.41, 0.05)
    step = np.array([1.0, -1.0])[:, None, None, None] * V
    xy = C + W * (axial[None, :, None, None] * U + step * across[None, None, :, None])
    limit = np.array(gray.shape[::-1]) - 1

    def sample(xy):
        return cv.remap(
            gray.astype("f"),
            xy.reshape(-1, len(across), 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).reshape(xy.shape[:-1])

    inside = xy - step * 0.1 * W
    outside = xy + step * 0.1 * W

    def visible(p):
        return ((p >= 0) & (p < limit)).all(-1)

    strength = np.minimum(1, abs(sample(outside) - sample(inside)) / 32)
    scores = np.where(visible(outside), strength, 0.75 * visible(inside))
    # Lock both edges near the controls (+/- 0.8 spacings, samples
    # 32..48). Extend to the contiguous interval of best support.
    widths = scores[:, 32:49, :].mean(1).argmax(1)
    response = np.take_along_axis(scores, widths[:, None, None], -1).mean(0)[:, 0]
    excess = np.r_[0, np.cumsum(response - 0.58)]
    start = excess[:33].argmin()
    end = 48 + excess[49:].argmax()
    left, right = across[widths]
    if response[start : end + 1].mean() < 0.73 or axial[end] - axial[start] < 1.7 * (
        left + right
    ):
        return
    corners = np.array(
        [
            [axial[start], left],
            [axial[start], -right],
            [axial[end], -right],
            [axial[end], left],
        ]
    )
    return C + W * corners @ np.stack([U, V])


def _cross_case(g):
    contours = None
    for C, U, H, W, b in _crosses(g):
        if contours is None:
            contours = list(_cases(g))
        for a in contours:
            _x, _y, w, h, t = a
            u = np.array([-np.sin(np.deg2rad(t)), np.cos(np.deg2rad(t))])
            v = np.array([u[1], -u[0]])
            # Axis aligned with long pair and centered across case, all buttons inside.
            if (
                1.35 * W < w < 3 * W
                and abs(U @ v) < 0.28
                and abs((C - a[:2]) @ v) < 0.14 * w
                and abs((C - a[:2]) @ u) < 0.5 * (h - H - b[:, 2].mean() * 0.7)
            ):
                return _poly(a), b
        q = _capsule_case(g, C, U, W, b)
        if q is not None:
            return q, b


def _mass(gray):
    # Local contrast reversals distinguish controls from flat surfaces.
    g = gray.astype("f")
    a = g[:, 1:-1] - g[:, :-2]
    b = g[:, 1:-1] - g[:, 2:]
    x = np.pad(np.where(a * b > 0, np.minimum(abs(a), abs(b)), 0), ((0, 0), (1, 1)))
    a = g[1:-1, :] - g[:-2, :]
    b = g[1:-1, :] - g[2:, :]
    y = np.pad(np.where(a * b > 0, np.minimum(abs(a), abs(b)), 0), ((1, 1), (0, 0)))
    return cv.blur(np.minimum(50, x + y), (7, 7))


def _proposals(u, levels):
    """Oriented detail regions with threshold and rectangular fill ratio."""
    for k in levels:
        contours = cv.findContours(
            (u >= k).astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]
        for q in contours:
            if len(q) < 5:
                continue
            (x, y), (w, h), theta = cv.minAreaRect(q)
            if h > w:
                w, h, theta = h, w, theta - 90
            area = cv.contourArea(q)
            if w < 12 or h < 2 or w > 9 * h:
                continue
            yield np.array([x, y, w, h, theta, k, area / (w * h)])


def _strips(g):
    output = []
    for a in _proposals(_mass(g), [5, 8, 12, 16, 20, 25]):
        _x, _y, w, h, _t, _k, r = a
        if not (w >= 17 and 1.85 * h <= w <= 7 * h and r > 0.56 and h > 4):
            continue
        if any(
            np.linalg.norm(b[:2] - a[:2]) < w * 0.1 and 0.75 < w / b[2] < 1.3
            for b in output
        ):
            continue
        output.append(a)
    return output


def _overlap(a, b):
    """Along-axis offset of a denser panel inside a longer strip, if aligned."""
    x, y, w, h, t, k, _r = a
    X, Y, W, H, T, K, _R = b
    if not (1.28 * w < W < 2.9 * w and 0.8 * h < H < 1.85 * h and K < k):
        return
    q = np.deg2rad(t - T)
    if abs(np.sin(q)) > 0.24:
        return
    u, v = np.cos(np.deg2rad(T)), np.sin(np.deg2rad(T))
    dx, dy = x - X, y - Y
    along, across = dx * u + dy * v, -dx * v + dy * u
    if abs(across) > 0.27 * H or abs(along) > 0.7 * (W - w):
        return
    return abs(along) / W


def _poly(a):
    x, y, w, h, t = a[:5]
    return cv.boxPoints(((float(x), float(y)), (float(w), float(h)), float(t)))


def _rotated(g, a):
    x, y, w, h, t, _k, _r = a
    th = np.deg2rad(t)
    u, v = np.cos(th), np.sin(th)
    U, V = 96, 32
    steps = (np.arange(U) + 0.5) / U - 0.5
    across = ((np.arange(V) + 0.5) / V - 0.5)[:, None]
    X = x + steps * w * u - across * h * v
    Y = y + steps * w * v + across * h * u
    return cv.remap(
        g.astype("f"),
        X.astype("f"),
        Y.astype("f"),
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REPLICATE,
    )


def _spectrum(g, a):
    """Require coherent spacing in two dimensions in the same subwindow."""
    z = _rotated(g, a)
    z -= cv.GaussianBlur(z, (0, 0), 3)
    windows = np.stack([z[:, :62], z[:, -62:], z[:, 17:79]])
    windows = (
        windows
        * np.hanning(32)[None, :, None] ** 0.5
        * np.hanning(62)[None, None, :] ** 0.5
    )
    f = np.abs(np.fft.rfft2(windows, s=[64, 124], axes=(-2, -1)))
    f /= abs(windows).sum(axis=(1, 2))[:, None, None] + 1
    # The FFT is padded to twice each window dimension. Search roughly
    # 4.5-15 columns and 2-6 rows, allowing small misalignments.
    hori = f[:, np.r_[-3:4], 9:31].max((1, 2))
    vert = f[:, np.r_[4:13, -12:-3], :5].max((1, 2))

    return np.any((np.minimum(hori, vert) > 0.35) & (hori * vert > 0.19))


def propose(gray):
    """At most one remote and its directly measured control regions."""
    if min(gray.shape) < 8:
        return
    limit = np.array(gray.shape[::-1]) - 1

    def clip(q):
        return np.clip(q, 0, limit)

    cross = _cross_case(gray)
    if cross is not None:
        q, buttons = cross
        parts = [("remote", clip(q))]
        for x, y, w, h, angle, _ in buttons:
            rect = _poly([x, y, w, h, np.rad2deg(angle)])
            parts.append(("remote_button", clip(rect)))
        yield 0.90, parts
        return
    dense = _strips(gray)
    for a in dense:
        w, h, _, k = a[2:6]
        if k < 10 or w < 20 or h < 6 or not 2 * h < w < 5 * h:
            continue
        for outer in dense:
            if (_overlap(a, outer) or 0) < 0.08:
                continue
            if _spectrum(gray, a):
                # The strip spans the controls. Allow a short margin for blank end caps.
                body = outer.copy()
                body[2] *= 1.2
                yield (
                    0.81,
                    [("remote", clip(_poly(body))), ("remote_keypad", clip(_poly(a)))],
                )
                return
