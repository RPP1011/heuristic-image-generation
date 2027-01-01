"""Detect a patch of facade using two parallel rows of repeated openings.

The pane hypotheses are evidence only. Their edges can also come from
occluders, so do not expand the patch to a whole building or emit panes.
"""

import cv2
import numpy as np

RULE = "paired openings across two floors of a building"


def rects(gray):
    # Boxes with lighter piers, lintels and sills on all four sides.
    gray = gray[: round(gray.shape[0] * 0.74)]
    H, W = gray.shape
    a = cv2.integral(gray, sdepth=cv2.CV_32F)
    out = []
    for w, h in [
        (2, 3),
        (2, 5),
        (3, 4),
        (3, 7),
        (4, 5),
        (4, 9),
        (5, 7),
        (6, 10),
        (7, 7),
        (8, 12),
        (10, 9),
        (10, 15),
        (14, 17),
    ]:
        r = max(1, w // 3)
        s = max(1, h // 4)
        X = W - w - 2 * r + 1
        Y = H - h - 2 * s + 1
        if X < 1 or Y < 1:
            continue

        def q(x, y, b, t, X=X, Y=Y):
            return (
                a[y + t : y + t + Y, x + b : x + b + X]
                + a[y : y + Y, x : x + X]
                - a[y : y + Y, x + b : x + b + X]
                - a[y + t : y + t + Y, x : x + X]
            ) * (1.0 / (b * t))

        center = q(r, s, w, h)
        left_side = q(0, s, r, h)
        z = q(r + w, s, r, h)
        u = q(r, 0, w, s)
        v = q(r, s + h, w, s)
        m = np.minimum(np.minimum(left_side, z), np.minimum(u, v)) - center
        strength = m * 0.6 + ((left_side + z + u + v) * 0.25 - center) * 0.4
        mask = (
            (m > 3)
            & (strength >= 12)
            & (strength == cv2.dilate(strength, np.ones((3, 3), np.uint8)))
        )
        y, x = np.where(mask)
        if len(x):
            out.extend(
                zip(
                    strength[y, x] * (w * h) ** 0.17,
                    x + r + w / 2,
                    y + s + h / 2,
                    [w] * len(x),
                    [h] * len(x),
                    center[y, x],
                    (u[y, x] + v[y, x] + left_side[y, x] + z[y, x]) * 0.25,
                )
            )
    if not out:
        return np.empty((0, 7))
    out.sort(reverse=True)
    keep = []
    taken = np.zeros((2 * H + 1, 2 * W + 1), np.uint8)
    for t in out:
        _, x, y, w, h, _, _ = t
        i = int(x * 2)
        j = int(y * 2)
        if taken[j, i]:
            continue
        taken[j - h : j + h + 1, i - w : i + w + 1] = 1
        keep.append(t)
        if len(keep) >= 240:
            break
    return np.asarray(keep)


def box(x, y, w, h):
    return [
        (x - w / 2, y - h / 2),
        (x + w / 2, y - h / 2),
        (x + w / 2, y + h / 2),
        (x - w / 2, y + h / 2),
    ]


def _paired(gray):
    a = rects(gray)
    if len(a) < 6:
        return []
    _g, x, y, w, h, m, wall = a.T
    dy = y[None, :] - y[:, None]
    dx = x[None, :] - x[:, None]
    u, v = np.where(
        (dy >= 1.25 * h[:, None])
        & (dy <= 3.2 * h[:, None])
        & (abs(dx) <= 0.135 * dy + 0.65)
        & (abs(w[:, None] - w) <= (w[:, None] + w) * 0.34)
        & (abs(h[:, None] - h) <= (h[:, None] + h) * 0.26)
        & (abs(wall[:, None] - wall) < 48)
        & (y[:, None] < 0.40 * gray.shape[0])
    )
    if len(u) < 3:
        return []
    pitch = dy[u, v]
    slant = dx[u, v]
    cx = (x[u] + x[v]) * 0.5
    pairs = np.arange(len(u))
    results = []
    for i in pairs:
        rho = cx - cx[i]
        d = abs(rho)
        mask = (
            (d >= max(2, w[u[i]] * 0.86))
            & (d < pitch[i] * 5.5)
            & (abs(pitch - pitch[i]) < pitch[i] * 0.18 + 1)
            & (abs(slant - slant[i]) < 1 + 0.075 * pitch[i])
            & (abs(y[u] - y[u[i]]) < 1.6 + d * 0.22)
            & (abs(w[u] - w[u[i]]) < 2 + 0.7 * w[u[i]])
            & (abs(h[u] - h[u[i]]) <= 1 + 0.4 * h[u[i]])
        )
        ids = pairs[mask]
        if len(ids) < 2:
            continue
        slopes = (y[u[ids]] - y[u[i]]) / rho[ids]
        slope = np.median(slopes)
        err = np.maximum(
            abs(y[u] - y[u[i]] - slope * rho), abs(y[v] - y[v[i]] - slope * rho)
        )
        z = pairs[mask & (err <= 1.1 + 0.11 * pitch[i])]
        if len(z) < 2:
            continue
        group = [i]
        for j in sorted(z, key=lambda j: err[j]):
            if all(abs(cx[k] - cx[j]) >= 0.85 * max(w[u[j]], w[u[k]]) for k in group):
                group.append(j)
        if len(group) < 3:
            continue
        members = np.r_[u[group], v[group]]
        if np.ptp(x[members]) < 0.58 * pitch[i]:
            continue
        if min(y[members]) > 0.40 * gray.shape[0] or pitch[i] < 6:
            continue
        if np.std(wall[members]) > 32 or np.std(m[members]) > 38:
            continue
        if np.mean(wall[members]) < 90:
            continue
        if np.mean(w[members]) / np.mean(h[members]) > 1.15:
            continue
        if np.std(h[members]) / np.mean(h[members]) > 0.4:
            continue
        if np.ptp(x[members]) < 17:
            continue
        left = max(0, int(np.min(x[members] - w[members] * 0.5)))
        top = max(0, int(np.min(y[members] - h[members] * 0.5)))
        right = int(np.max(x[members] + w[members] * 0.5))
        bottom = int(np.max(y[members] + h[members] * 0.5))
        patch = gray[top:bottom, left:right]
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
        axiality = (abs(abs(gx) - abs(gy))).sum() / (
            abs(gx).sum() + abs(gy).sum() + 0.01
        )
        if axiality < 0.51:
            continue
        # Cross-floor shape consistency test.
        # Average edge orientations and intensity across projected rows.
        minx, maxx = np.min(x[members]), np.max(x[members])
        xx = np.arange(round(minx), round(maxx) + 1)
        off = np.arange(-4, 13)[:, None] / 8
        yy = (
            np.round(y[u[i]] + slope * (xx - cx[i]) + pitch[i] * off)
            .astype(int)
            .clip(0, gray.shape[0] - 1)
        )
        vals = gray[yy, xx].astype(float)
        prof = vals.mean(1)
        window = (prof[3:6].mean() + prof[11:14].mean()) * 0.5
        bar = prof[7:10].mean()
        band = bar - window
        di = np.abs(np.diff(vals, axis=1))
        quiet = di[7:10].mean() / (di[[3, 4, 5, 11, 12, 13]].mean() + 1)
        floor1 = vals[3:6].mean(0)
        floor2 = vals[11:14].mean(0)
        similar = np.mean((floor1 - floor1.mean()) * (floor2 - floor2.mean())) / (
            np.std(floor1) * np.std(floor2) + 1
        )
        if band < 6 or similar < 0.33 or quiet > 0.77:
            continue
        score = float(
            round(3 * similar + 4 * axiality + min(band / 22, 1.6) - 2.8 * quiet, 3)
        )
        left = np.min(x[members] - w[members])
        top = np.min(y[members] - h[members] * 0.75)
        right = np.max(x[members] + w[members])
        bottom = np.max(y[members] + h[members] * 0.75)
        if score < 3.55:
            continue
        results.append(
            (
                score,
                [(left, top), (right, top), (right, bottom), (left, bottom)],
                [box(x[k], y[k], w[k], h[k]) for k in members],
            )
        )
    return sorted(results, reverse=True)[:1]


def detect(gray):
    """List of (raw score, extent, paired windows) in input pixel-edge coordinates.
    Extent denotes a patch of visible facade, not an entire building outline.
    Paired windows denote rectangular frame-like evidence, not semantic claims.
    Input unpadded uint8 luminance; 160 px longest dimension.
    """
    out = []
    for score, poly, panes in _paired(gray):
        left, top = (max(0, round(x)) for x in poly[0])
        right = min(gray.shape[1], round(poly[2][0]))
        bottom = min(gray.shape[0], round(poly[2][1]))
        patch = gray[top:bottom, left:right].astype(float)
        # Require primarily vertical frames. Reject horizontal boards/seams.
        if np.mean(abs(np.diff(patch, axis=1))) < np.mean(abs(np.diff(patch, axis=0))):
            continue
        if np.mean((patch < 20) | (patch > 240)) > 0.1:
            continue
        # A bright display/sign and the region over it can have very different medians.
        if top >= 3 and abs(np.median(patch) - np.median(gray[:top, left:right])) > 55:
            continue
        visible = [(left, top), (right, top), (right, bottom), (left, bottom)]
        out.append((score, visible, panes))
    return out
