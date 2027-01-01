"""Find close profiles with a spotted neck entering the frame.

Only a resolved network of dark patches can seed the search. The patches
measure scale and neck direction. They are never emitted as texture or
individual parts. The head is a fitted profile, including an inferred muzzle.
"""

import cv2 as cv
import numpy as np


def _clusters(edges):
    """Connected components of the undirected patch adjacency graph."""
    seen = np.zeros(len(edges), bool)
    for start in range(len(edges)):
        if seen[start]:
            continue
        seen[start] = True
        group = [start]
        for current in group:
            neighbors = np.flatnonzero(edges[current] & ~seen)
            seen[neighbors] = True
            group.extend(neighbors)
        if len(group) >= 7:
            yield np.sort(group)


def _patches(g):
    """Require a bright rim followed by other dark patches in multiple directions."""
    a = cv.adaptiveThreshold(
        g, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 19, 9
    )
    n, labels, stats, centroids = cv.connectedComponentsWithStats(a)
    _, _, w, h, size = stats.T
    valid = np.where(
        (np.arange(n) > 0)
        & (size >= 8)
        & (size < 350)
        & (size > 0.46 * w * h)
        & (np.minimum(w, h) >= 3)
        & (np.maximum(w, h) < 2.7 * np.minimum(w, h))
    )[0]
    if len(valid) < 7:
        return
    r = np.sqrt(size[valid] / np.pi)
    mid = centroids[valid]
    angle = np.arange(16) * np.pi / 8
    rad = np.arange(0.15, 2.8, 0.20)
    xy = (
        mid[:, None, None, :]
        + np.stack([np.cos(angle), np.sin(angle)], 1)[None, :, None, :]
        * rad[None, None, :, None]
        * r[:, None, None, None]
    )
    v = (
        cv.remap(
            g,
            xy.reshape(-1, len(rad), 2).astype("f4"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(*xy.shape[:-1])
        .astype("f4")
    )
    hi = v[:, :, 3:10].max(2)
    lo = v[:, :, :3].mean(2)
    outer = v[:, :, 8:].min(2)
    diff = hi - lo
    strength = np.minimum(diff, 90).mean(1)
    wrap = np.minimum(hi - outer, 65).mean(1)
    quality = strength * 0.6 + wrap * 0.4
    keep = (quality > 23) & ((r >= 2.32) | (quality >= 51))
    if keep.sum() < 7:
        return
    valid = valid[keep]
    mid = mid[keep]
    r = r[keep]
    quality = quality[keep]
    dist = np.linalg.norm(mid[:, None, :] - mid[None, :, :], axis=2) / (
        r[:, None] + r[None, :]
    )
    d = dist < 1.84
    d &= np.maximum(r[:, None], r[None, :]) < 2.2 * np.minimum(r[:, None], r[None, :])
    for group in _clusters(d):
        points = mid[group]
        radii = r[group]
        if radii.mean() < 2.8 or quality[group].mean() <= 48:
            continue
        yield points, radii, valid[group], labels


def _seeds(g):
    """Reject regular grids using both edge and neighbor orientations."""
    for mid, r, v, labels in _patches(g):
        gx = cv.Sobel(g, cv.CV_32F, 1, 0)
        gy = cv.Sobel(g, cv.CV_32F, 0, 1)
        roi = np.zeros(np.max(labels) + 1, dtype="u1")
        roi[v] = 1
        sel = cv.dilate(roi[labels], np.ones((3, 3), dtype="u1")).astype(bool)
        x = gx[sel]
        y = gy[sel]
        mag = np.hypot(x, y)
        angle = np.arctan2(x, y)
        alignment = np.abs((np.exp(4j * angle) * mag).sum() / max(1.0, mag.sum()))
        _, s, V = np.linalg.svd(mid - mid.mean(0), full_matrices=False)
        aspect = s[0] / (s[1] + 0.5 * np.mean(r))
        tilt = abs(V[0, 1])
        xy = (
            mid[:, None]
            + np.stack(
                [np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], 1
            )[None]
            * r[:, None, None]
        )
        area = np.pi * (r**2).sum()
        density = area / cv.contourArea(cv.convexHull(xy.astype("f4").reshape(-1, 2)))
        dx, dy = (mid[:, None, :] - mid[None, :, :]).T
        d = np.hypot(dx, dy) / (r[:, None] + r[None, :])
        adj = (d > 0) & (d < 1.57)
        arg = np.arctan2(dx, dy)[adj]
        regularity = np.abs(np.exp(4j * arg).mean()) if len(arg) else 1
        if (
            alignment < 0.16
            and aspect >= 1.5
            and tilt > 0.20
            and density > 0.285
            and regularity < 0.56
        ):
            yield mid, r, V[0] * np.sign(V[0, 1])


def _fit(g, pts, r, n):
    """Score a fan of neck continuations and articulated muzzle directions."""
    size = np.array(g.shape[::-1])
    scale = r.mean()
    pos = (pts - pts.mean(0)) @ n
    base = pts.mean(0) + n * pos.max()
    tip = pts.mean(0) + n * pos.min()
    if min(*base, *(size - base)) > 3.5 * scale:
        if min(tip[0], size[0] - tip[0]) > 3.5 * scale:
            return
        base, tip, n = tip, base, -n
    if (pos.max() - pos.min()) / scale < 7.8:
        return
    if np.std(g[np.rint(pts[:, 1]).astype(int), np.rint(pts[:, 0]).astype(int)]) > 40:
        return
    # A near-vertical base gives less direction information than the frame margin.
    side = -np.sign(n[0])
    if n[1] > 0.96:
        side = np.sign(size[0] / 2 - tip[0])
    if not side:
        return
    # upper direction, length, orientation of head
    fan = np.arange(-0.74, 2.38, 0.105)
    fan = fan[np.abs(fan - np.arcsin(n[1])) < 0.87]
    angles, extension, head, length = np.array(
        np.meshgrid(fan, np.arange(2, 19), [0.2, 0.55, 0.90], [5.0, 8.5])
    ).reshape(4, -1)
    dx = np.stack((np.cos(angles) * side, -np.sin(angles)), 1)
    normal = np.stack((np.sin(angles) * side, np.cos(angles)), 1)
    eye = tip + dx * extension[:, None] * scale
    forward = np.stack((np.cos(head) * side, np.sin(head)), 1)
    down = np.stack((-np.sin(head) * side, np.cos(head)), 1)

    def score(origin, u, v, tmin, tmax, hw):
        # Compare texture inside each hypothesized strip to its two flanks.
        xy = (
            origin[:, None, None, :]
            + u[:, None, None, :] * np.linspace(tmin, tmax, 9).T[:, :, None, None]
            + v[:, None, None, :] * np.linspace(-2, 2, 11)[None, None, :, None] * hw
        )
        obs = (
            cv.remap(tex, xy.reshape(-1, 11, 2).astype("f4"), None, cv.INTER_LINEAR)
            .reshape(-1, 9, 11)
            .mean(axis=1)
        )
        return obs[:, 3:8].mean(1) - 0.54 * obs[:, [0, 1, 9, 10]].mean(1)

    t = cv.morphologyEx(g, cv.MORPH_GRADIENT, np.ones((5, 5), "u1"))
    tex = cv.blur(np.minimum(t, 150), (5, 5)).astype("f4")
    neck_score = score(
        eye, -dx, normal, np.zeros_like(extension), extension * scale, 2.55 * scale
    )
    head_score = score(
        eye,
        forward,
        down,
        np.ones_like(extension) * (-2.1 * scale),
        length * scale,
        2.55 * scale,
    )
    scores = (
        0.48 * neck_score
        + head_score
        - 1.2 * abs(extension - 8)
        - 10 * abs(angles - np.arcsin(n[1]))
        - 2 * head
        + length
    )
    dark = cv.morphologyEx(g, cv.MORPH_BLACKHAT, np.ones((9, 9), "u1"))
    patch = cv.blur(dark, (7, 7))
    eye_peaks = cv.remap(
        patch, eye[:, None].astype("f4"), None, cv.INTER_LINEAR
    ).ravel()
    scores += 0.54 * eye_peaks
    k = scores.argmax()
    if min(*eye[k], *(size - eye[k])) < 2 * scale or scores[k] < 100:
        return
    if min(eye[k, 0], size[0] - eye[k, 0]) < 4 * scale:
        return
    h = eye[k] + scale * (
        forward[k]
        * np.array(
            [
                [-2.5],
                [-2.5],
                [2],
                [length[k]],
                [length[k] + 0.25],
                [0.55 * length[k]],
                [1],
            ]
        )
        + down[k] * np.array([[2], [-3.2], [-3], [-1.7], [1.4], [2.0], [3.0]])
    )
    if np.any(h < -0.5 * scale) or np.any(h > size + 0.5 * scale):
        return
    # A bright seam around the last patch can impersonate an eye. Require
    # independent local contrast at the far end of the proposed muzzle.
    muzzle = np.rint(eye[k] + length[k] * forward[k] * scale).astype(int)
    if np.any(muzzle < 0) or np.any(muzzle >= size):
        return
    if tex[muzzle[1], muzzle[0]] < 75:
        return
    top = eye[k] + normal[k] * np.array([[-2.0], [2.0]]) * scale
    parts = _parts(g.shape, pts, r, n, side, eye[k], top, h)
    if parts:
        return float(scores[k]), parts


def _parts(shape, pts, r, n, side, center, top, profile):
    """Taper upright clusters to curb spill onto an overlapping animal."""
    scale = r.mean()
    size = np.array(shape[::-1])
    rays = np.stack(
        (np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)), 1
    )
    spots = (pts[:, None] + r[:, None, None] * rays[None] * 1.6).reshape(-1, 2)
    if n[1] > 0.8:
        distance = (pts - center) * [side, 1]
        far = distance[:, 1] > scale * 6
        if far.sum() >= 3:
            # For an upright neck the highest spots should line up with a lower one.
            slope = -distance[far, 0] / distance[far, 1]
            spine = max(
                0.15,
                min(
                    np.quantile(slope, 0.75),
                    (center[0] if side > 0 else size[0] - center[0])
                    / distance[far, 1].max(),
                ),
            )
            survey = (spots - center) * [side, 1]
            wide = survey[:, 1] * 0.09 + scale * 2
            spots = spots[np.abs(survey[:, 0] + spine * survey[:, 1]) < wide]
    if len(spots) < 3:
        return

    def hull(*points):
        c = cv.convexHull(np.clip(np.vstack(points), 0, size).astype("f4"))
        return _outline(c, scale, 0.15)

    head = hull(profile)
    neck = hull(spots, top)
    if neck is None or head is None:
        return
    # Split at a cross-section of the fitted neck so moving the upper
    # neck or its child leaves no duplicate silhouette on the trunk.
    along = (neck - center) @ n
    cut = 0.58 * along.max()
    if cut <= 0:
        return
    prev = np.roll(neck, 1, axis=0)
    offset = along - cut
    before = np.roll(offset, 1)
    crosses = (offset > 0) != (before > 0)
    t = (offset[crosses] / (offset[crosses] - before[crosses]))[:, None]
    seam = (1 - t) * neck[crosses] + t * prev[crosses]
    if len(seam) != 2:
        return
    trunk = hull(seam, neck[offset > 0])
    upper = hull(seam, neck[offset <= 0])
    if trunk is not None and upper is not None:
        return [("giraffe", trunk), ("giraffe_neck", upper), ("giraffe_head", head, 1)]


def _outline(c, scale, start):
    for eps in np.arange(start, 5, 0.1):
        q = cv.approxPolyDP(c, eps * scale, True)[:, 0]
        if len(q) <= 12:
            if len(q) >= 3 and cv.contourArea(q) > 1:
                return q
            return None
    return None


def propose(gray):
    """Yield score and editable polygons in unpadded input pixel coordinates."""
    for seed in _seeds(gray):
        result = _fit(gray, *seed)
        if result:
            yield result
