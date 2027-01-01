"""Measure a bowl by a narrow raised lip around a textured interior.

An oblique view can expose only the front lip. A view from above needs
consistent arcs on both sides when the rim is broad. Body depth behind
the front edge is estimated. The interior role says nothing about the food.
"""

import cv2 as cv
import numpy as np

from . import bowl_shape


def _anchors(gray):
    """Fit projected circles to convex boundaries across scales and edge types."""
    sm = cv.GaussianBlur(gray, (3, 3), 0.7)
    seen = set()
    for level in (*range(35, 245, 25), -42, -90):
        mask = (
            (sm < level).astype("u1") if level > 0 else cv.Canny(sm, -level, -2 * level)
        )
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            _, _, a, b = cv.boundingRect(c)
            if a < 30 or b < 0.36 * a or b > 1.2 * a or len(c) > 6 * a:
                continue
            area = cv.contourArea(c) / (a * b)
            if (level > 0 and area < 0.27) or area > 0.86:
                continue
            hull = cv.convexHull(c)
            if len(hull) < 8:
                continue
            fill = cv.contourArea(hull) / (a * b)
            if fill < (0.65 if level > 0 else 0.52) or fill > 0.857:
                continue
            (u, v), (minor, major), ang = cv.fitEllipse(hull)
            cs, sn = np.cos(np.deg2rad(ang - 90)), np.sin(np.deg2rad(ang - 90))
            r = 0.5 * np.hypot(cs * major, sn * minor)
            if r < 20 or r > 0.64 * gray.shape[1]:
                continue
            t = cs * sn * (major * major - minor * minor) / (4 * r * r)
            k = major * minor / (4 * r * r)
            if not 0.40 < k < 0.955 or abs(t) >= 0.23:
                continue
            dx, dy = hull[:, 0, :].T - [[u], [v]]
            error = np.mean(abs(np.hypot(dx, (dy - dx * t) / k) / r - 1))
            if error >= 0.045:
                continue
            key = (round(u), round(v), round(r), round(t * r), round(k * r))
            if key not in seen:
                seen.add(key)
                yield u, v, r, t, k, error


def _sample(gray, anchors):
    x, y, r, t, k, _ = [c[:, None, None] for c in np.asarray(anchors).T]
    a = 2 * np.pi * np.arange(72) / 72
    dx, dy = np.cos(a), np.sin(a)
    radii = np.arange(1, 60)[None, :, None] / 45
    xx = x + r * radii * dx
    yy = y + r * radii * (dx * t + k * dy)
    return bowl_shape._read(gray, xx, yy)


def _response(values):
    """Cap contrast so a single highlight cannot explain an entire edge."""
    return np.clip(values / 50, -1, 1)


def _profile(a):
    band = a[:, 36:51]
    rim = band.max(1)
    inner = rim - a[:, 32:37].mean(1)
    outer = rim - a[:, 53:59].mean(1)
    support = np.clip(np.minimum(inner, outer) / 45, -1, 1).mean(1)
    width = (band > (rim[:, None, :] - 24)).sum(1).mean(1)
    contrast = _response(rim - a[:, 18:35].mean(1)).mean(1)
    return support, width, contrast, rim.mean(1)


def _measure(samples, anchors):
    # Reject plain disks and bands of parallel stripes. Content should vary
    # along rays and around rings, independently of the outer silhouette.
    core = samples[:, 10:31]
    radial, angular = [
        np.minimum(1, abs(np.diff(core, axis=axis)) / 18).mean((1, 2))
        for axis in (1, 2)
    ]
    content = (angular > 0.30) & (radial > 0.225)
    front = samples[:, :, 4:32]
    lip, width, inner, level = _profile(front)
    rear, back_width, back_inner, _ = _profile(samples[:, :, 40:68])
    fall = _response(front[:, 39:50] - front[:, 42:53]).mean(2).max(1)
    rise = _response(front[:, 39:50] - front[:, 36:47]).mean(2).max(1)
    texture = abs(np.diff(front[:, 41:48], axis=2)).mean((1, 2))
    thin = (
        (lip > 0.50)
        & (fall > 0.50)
        & (rise > 0.48)
        & (width < 5.50)
        & (inner > 0.72)
        & (back_inner > 0.65)
        & (level > 140)
        & (texture < 24)
    )
    edge = samples[:, 35:45] - samples[:, 40:50]
    polarity = abs(np.clip(edge / 40, -1, 1).mean(2)).max(1)
    coverage = np.minimum(
        1, abs(samples[:, 38:49] - samples[:, 35:46]).max(1) / 45
    ).mean(1)
    peak = samples[:, 38:47].max(1)
    interior = _response(peak - samples[:, 32:37].mean(1)).mean(1)
    both = (
        (polarity > 0.72)
        & (coverage > 0.86)
        & (lip > 0.64)
        & (rear > 0.57)
        & (inner > 0.80)
        & (back_inner > 0.70)
        & (peak.std(1) < 18)
        & (level > 145)
        & (width < 8)
        & (back_width < 8)
    )
    error = np.asarray(anchors)[:, -1]
    score = (
        0.22 * polarity
        + 0.18 * coverage
        + 0.2 * interior
        + 0.2 * lip
        + 0.2 * back_inner
        + 0.15 * inner
        + 0.04 * np.minimum(back_width - width, 3)
        - error * 4
    )
    for j in np.where(content & (thin | both))[0]:
        # A decorative band on a plate often has a second, brighter band
        # immediately outside it. Prefer a single raised lip and recover its
        # outer edge even when the initial contour traced its inner edge.
        band = samples[j, 36:51]
        ridge = band.max(0)
        beyond = samples[j, 51:59].max(0)
        if np.clip((ridge - beyond) / 60, -1, 1).mean() < 0.15:
            continue
        x, y, r, t, k, err = anchors[j]
        supported = ridge > samples[j, 31:35].mean(0) + 20
        if not supported.any():
            continue
        outer = 51 - (band[::-1] >= ridge - 24).argmax(0)
        scale = np.clip(np.median(outer[supported]) / 45, 0.95, 1.10)
        yield float(score[j]), (x, y, r * scale, t, k, err), float(width[j])


def _parts(gray, anchor, width):
    x, y, r, t, k, _ = anchor
    a = np.arange(12) * np.pi / 6
    extent = np.column_stack([np.cos(a), np.cos(a) * t + np.sin(a) * k])
    center = np.array([x + 0.5, y + 0.5])
    rim = center + r * extent
    inner = center + (r - max(1.2, r * width / 45)) * extent
    # The contour supplies the rim. Project a short wall below the front
    # half, shrinking its extent as the view approaches overhead.
    shell = rim.copy()
    shell[1:6, 1] += r * 0.55 * (1 - k) * np.sin(a[1:6])

    def clip(p):
        return np.clip(p, 0, gray.shape[::-1])

    return [
        ("bowl", clip(shell)),
        ("bowl_rim", clip(rim)),
        ("bowl_interior", clip(inner), 1),
    ]


def propose(gray):
    """Yield distinct filled bowls in the unpadded input pixel coordinates."""
    anchors = list(_anchors(gray))
    if not anchors:
        return
    scores = _measure(_sample(gray, anchors), anchors)
    accepted = []
    for score, p, width in sorted(scores, key=lambda result: -result[0]):
        x, y, r = p[:3]
        if any(np.hypot(x - u, y - v) < 0.7 * max(r, w) for u, v, w in accepted):
            continue
        accepted.append((x, y, r))
        yield score, _parts(gray, p, width)


def combined(gray):
    """Preserve earlier side views and avoid duplicate labels for a bowl."""
    seen = []
    for score, parts in bowl_shape.propose(gray):
        seen.append(parts[0][1])
        yield score, parts
    for score, parts in propose(gray):
        q = parts[1][1]
        if not any(
            np.linalg.norm(q.mean(0) - b.mean(0))
            < 0.35 * max(np.ptp(q[:, 0]), np.ptp(b[:, 0]))
            for b in seen
        ):
            yield score, parts
