"""Test a front-loading washer hypothesis from a glass ellipse, rim and casing."""

import cv2
import numpy as np


def seeds(g):
    h, w = g.shape
    field = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0.75), 40, 90, L2gradient=True)
    for path in cv2.findContours(field, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        _, _, a, b = cv2.boundingRect(path)
        if (
            len(path) < 22
            or min(a, b) < 10
            or max(a, b) < 11
            or min(a, b) / max(a, b) < 0.2
        ):
            continue
        p = path[:, 0]
        p = p[(p[:, 0] > 1) & (p[:, 0] < w - 2) & (p[:, 1] > 1) & (p[:, 1] < h - 2)]
        if len(p) < 20:
            continue
        xy, (d, e), angle = cv2.fitEllipse(p)
        if d < 8 or e > min(90, 0.7 * max(w, h)) or d / e < 0.36:
            continue
        phi = angle * np.pi / 180
        mat = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
        err = abs(np.linalg.norm((p - xy) @ mat.T / [d / 2, e / 2], axis=1) - 1)
        if err.mean() > 0.055 or max(err) > 0.16:
            continue
        if not (0 <= xy[0] < w and 0 <= xy[1] < h):
            continue
        t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        dirs = np.array([np.cos(t) * d / 2, np.sin(t) * e / 2]).T @ mat
        yield np.array(xy), dirs


def fit(g, c, d):
    radii = np.linspace(0.72, 1.86, 39)
    xy = c + d[None, :, :] * radii[:, None, None]
    vals = cv2.remap(
        g, xy.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype("f")
    valid = ((xy >= 0) & (xy < np.array(g.shape[::-1]) - 1)).all(-1)
    shown = valid[16]
    if shown.mean() < 0.46:
        return
    contrast = vals[15:19, shown].mean(0) - vals[:6, shown].mean(0)
    if (
        contrast.mean() < 60
        or (contrast > 30).mean() < 0.80
        or contrast.std() > 0.38 * contrast.mean()
    ):
        return
    # Find second transition on the same radial lines. Require separate ramp after the inner light band.
    support = valid[26]
    x = vals[:, support]
    if support.mean() < 0.40:
        return
    local = x[14:28] - x[18:32]
    # Recover small variation in a uniform surface.
    k = local.argmax(0)

    # Locate the secondary seam by pooling the radial contrasts.
    best = local.mean(1).argmax()
    r = radii[18 + best]

    # A single transition to the bright surround also occurs on flat dots.
    # A separate seam must recur around the glass at a common relative depth.
    if (
        k.std() > 4
        or r > 1.68
        or local[best].mean() < 2
        or (local[best] > 3).mean() < 0.20
    ):
        return
    return float(r), float(np.median(vals[:6, shown]) + 0.60 * contrast.mean())


def outer(g, c, d, axis, s):  # axis zero means vertical side, one means top/bottom
    a, b = np.max(abs(d), axis=0)[[axis, 1 - axis]]
    span = np.linspace(-1.6, 1.45, 36) if axis == 0 else np.linspace(-1.45, 1.45, 36)
    reach = np.linspace(
        1.55 if not (axis == 1 and s == -1) else 1.85,
        2.85 if not (axis == 1 and s == -1) else 3.6,
        34,
    )
    n = np.arange(-0.28, 0.29, 0.04) if axis else np.arange(-0.14, 0.15, 0.035)
    yy, xx = np.meshgrid(span * b, s * reach * a)
    center = xx[:, None, :] + yy[:, None, :] * n[None, :, None]
    across = np.broadcast_to(yy[:, None, :], center.shape)
    q = np.stack((center, across), axis=-1)
    q = q.reshape(-1, len(span), 2)
    if axis:
        q = q[..., ::-1]
    q = q + c
    shift = np.eye(2)[axis] * max(1.25, a * 0.14)
    inside = cv2.remap(
        g,
        (q - s * shift).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    outside = cv2.remap(
        g,
        (q + s * shift).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    good = ((q >= 0) & (q < np.array(g.shape[::-1]) - 1)).all(-1)
    total = good.sum(1)
    delta = inside - outside
    # Reward a sustained step in the same direction along the whole side.
    score = ((np.clip(delta / 36, -0.8, 1)) * good).sum(1) / (total + 2)
    score[total < 14] = 0
    where = score.argmax()
    i, j = divmod(where, len(n))
    return [float(x) for x in [score[where], reach[i], n[j]]]


def cabinet(gray, center, dirs):
    rx, ry = np.max(abs(dirs), axis=0)
    h, w = gray.shape
    x, y = center
    edges = [outer(gray, center, dirs, a, s) for a in (0, 1) for s in (-1, 1)]
    left, right, top, bottom = edges
    if top[0] < 0.67 or max(left[0], right[0]) < 0.65:
        return
    # A missing edge is only plausible if the opposite side predicts
    # that the former lands at or outside the frame. No fixed crop side.
    for line, dist, opposite in ((left, x, right), (right, w - x, left)):
        if line[0] < 0.43:
            if dist > 1.22 * opposite[1] * rx:
                return
            line[1], line[2] = dist / rx, 0
    if min(left[1], right[1]) > 1.3 and min(left[1], right[1]) < 0.73 * max(
        left[1], right[1]
    ):
        return
    # The upper strip of controls needs more space than the lower lip.
    if bottom[0] < 0.43:
        if h - y > top[1] * ry:
            return
        bottom[1], bottom[2] = (h - y) / ry, 0
    if bottom[1] > top[1] or bottom[1] < 0.45 * top[1]:
        return

    def intersect(v, u, sign_x, sign_y):
        a, b = rx * v[1] * sign_x, ry * u[1] * sign_y
        return [(a + v[2] * b) / (1 - u[2] * v[2]), (b + u[2] * a) / (1 - u[2] * v[2])]

    panel = np.array(
        [
            intersect(left, top, -1, -1),
            intersect(right, top, 1, -1),
            intersect(right, bottom, 1, 1),
            intersect(left, bottom, -1, 1),
        ]
    )
    return np.clip(panel + center + 0.5, 0, [w, h]), float(
        top[0] + max(left[0], right[0])
    )


def propose(gray):
    """Require three nested geometries with independent boundary evidence."""
    accepted = []
    for center, dirs in seeds(gray):
        rx, ry = np.max(abs(dirs), axis=0)
        if rx > 1.25 * ry or rx < 5 or ry < 6:
            continue
        if any(np.linalg.norm(c - center) < rx for c in accepted):
            continue
        rings = fit(gray, center, dirs)
        if rings is None:
            continue
        rim, cabinet_level = rings
        body = cabinet(gray, center, dirs)
        if body is None:
            continue
        panel, score = body
        # Ornate dials also have a bright ring. Verify that the surrounding
        # front face sustains the step from glass to rim well into its corners.
        support = cv2.fillPoly(np.zeros_like(gray), [np.rint(panel).astype("i")], 1)
        yy, xx = np.nonzero(support)
        outside = ((xx - center[0]) / rx) ** 2 + ((yy - center[1]) / ry) ** 2 > 1.7**2
        if (
            not outside.any()
            or np.median(gray[yy[outside], xx[outside]]) < cabinet_level
        ):
            continue

        def ellipse(scale, center=center, dirs=dirs):
            pts = dirs[np.rint(np.arange(12) * len(dirs) / 12).astype(int)]
            return np.clip(center + 0.5 + scale * pts, 0, gray.shape[::-1])

        accepted.append(center)
        yield (
            score,
            [
                ("washing_machine", panel),
                ("washing_machine_door", ellipse(rim)),
                ("washing_machine_window", ellipse(1), 1),
            ],
        )
