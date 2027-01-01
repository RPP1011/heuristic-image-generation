"""Separate flying silhouettes by repeated shape, bilateral symmetry and wing extent.

The coarse scene locates isolated objects. The source resolves the direction
of each fuselage. No target count or predefined formation layout is used.
"""

import cv2 as cv
import numpy as np

from .aircraft_shape import _shorten


def _seeds(contours, horizon):
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        if (
            min(width, height) < 5
            or max(width, height) > 33
            or y + height > horizon + 1
        ):
            continue
        thin = min(cv.minAreaRect(contour)[1])
        if thin >= 3:
            yield x, y, width, height


def _reflection(points, center, support):
    # Compare all axes modulo a half turn. Bound the temporary array even
    # when the caller supplies a much larger source than the study frames.
    angles = np.arange(90) * np.pi / 90
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    p = points[:: max(1, (len(points) + 2047) // 2048)] - center
    reflected = 2 * (p @ directions.T)[:, :, None] * directions - p[:, None, :] + center
    x, y = np.moveaxis(np.floor(reflected).astype(int), -1, 0)
    ratio = support[y.clip(0, len(support) - 1), x.clip(0, support.shape[1] - 1)].mean(
        0
    )
    k = ratio.argmax()
    return directions[k], float(ratio[k])


def _repeated_arms(points, center, support, *, first=2, minimum=0.85):
    """Multiple similar arms around the centroid favor a rosette over a wing pair."""
    offset = points - center
    for divisions in range(first, 7):
        angle = 2 * np.pi / divisions
        a, b = np.cos(angle), np.sin(angle)
        turned = offset @ np.array([[a, b], [-b, a]]) + center
        x, y = np.floor(turned).astype(int).T
        if (
            support[y.clip(0, len(support) - 1), x.clip(0, support.shape[1] - 1)].mean()
            > minimum
        ):
            return True
    return False


def _component(mask):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return max(contours, key=cv.contourArea, default=None)


def _isolated(source, scale, rect):
    x, y, w, h = rect
    lo = np.maximum(0, (np.array([x - 2, y - 2]) * scale).astype(int))
    hi = (np.array([x + w + 2, y + h + 2]) * scale).astype(int)
    z = source[lo[1] : hi[1], lo[0] : hi[0]]
    if min(z.shape) < 7:
        return
    background = np.median(
        np.concatenate([z[:2].ravel(), z[-2:].ravel(), z[:, 0], z[:, -1]])
    )
    residual = abs(z.astype(float) - background)
    peak = np.percentile(residual, 98)
    if peak < 34:
        return
    mask = (residual > max(16, 0.36 * peak)).astype("u1")
    poly = _component(mask)
    if poly is None:
        return
    left, top, width, height = cv.boundingRect(poly)
    if (
        min(width, height) < 7
        or min(left, top) < 1
        or left + width >= mask.shape[1]
        or top + height >= len(mask)
    ):
        return
    return lo, mask, poly


def regular_marker(source, scale, rect):
    """Abstain on resolved, rotationally repeating or untapered signs."""
    patch = _isolated(source, scale, rect)
    if patch is None:
        return False
    _, mask, poly = patch
    short, long = sorted(cv.minAreaRect(poly)[1])
    if short < 12:
        return False
    if cv.contourArea(poly) > 0.94 * short * long:
        return True
    mask.fill(0)
    cv.drawContours(mask, [poly], 0, 1, -1)
    yy, xx = np.where(mask)
    points = np.c_[xx, yy] + 0.5
    return _repeated_arms(points, points.mean(0), mask, first=3, minimum=0.92)


def _measure(source, scale, rect):
    patch = _isolated(source, scale, rect)
    if patch is None:
        return
    lo, mask, poly = patch
    left, top, width, height = cv.boundingRect(poly)
    hull = cv.convexHull(poly)
    if cv.contourArea(hull) < 1 or cv.contourArea(poly) > 0.72 * cv.contourArea(hull):
        return
    if cv.arcLength(poly, True) < 1.23 * cv.arcLength(hull, True):
        return
    mask.fill(0)
    cv.drawContours(mask, [poly], 0, 1, -1)
    yy, xx = np.where(mask)
    points = np.c_[xx, yy] + 0.5
    center = points.mean(0)
    axis, score = _reflection(points, center, mask)
    if score < 0.71 or _repeated_arms(points, center, mask):
        return
    # This thumbnail is a transient comparison, never a latent field.
    silhouette = cv.resize(
        mask[top : top + height, left : left + width].astype("f"),
        (22, 22),
        interpolation=cv.INTER_AREA,
    )
    return {
        "size": np.array([width, height]),
        "silhouette": silhouette,
        "axis": axis,
        "symmetry": score,
        "center": center,
        "points": points,
        "offset": lo,
        "box": rect,
    }


def _compatible(a, b):
    if np.any(abs(a["size"] - b["size"]) >= 0.30 * np.minimum(a["size"], b["size"])):
        return False
    p, q = a["silhouette"], b["silhouette"]
    return np.minimum(p, q).sum() > 0.56 * np.maximum(p, q).sum()


def _parts(item, axis, size):
    # Cut each wing at the side of a central strip. A detached tail lobe
    # belongs to the body. No hidden full silhouette remains under the wings.
    points = item["points"]
    lateral = (points - item["center"]) @ np.array([-axis[1], axis[0]])
    core = np.zeros((points.max(0).astype(int) + 2)[::-1], "u1")
    xx, yy = points.astype(int).T
    core[yy, xx] = 1

    def outline(c):
        return (_shorten(c) + 0.5 + item["offset"]) / size

    wings = []
    for sign in (-1, 1):
        side = lateral * sign > 0.11 * np.ptp(lateral)
        u = np.zeros_like(core)
        u[yy[side], xx[side]] = 1
        c = _component(u)
        if c is None or cv.contourArea(c) < len(points) * 0.063:
            return
        cv.drawContours(core, [c], 0, 0, -1)
        wings.append(("aircraft_wing", outline(c)))
    body = _component(core)
    if body is None or cv.contourArea(body) < 0.08 * len(points):
        return
    return [("airplane", outline(body)), *wings]


def detect(gray, source, contours, horizon):
    """Return aircraft families along with the coarse regions they explain."""
    seeds = list(_seeds(contours, horizon))
    if len(seeds) < 2:
        return []
    if source is None:
        source = gray
    size = np.array(source.shape[::-1])
    scale = size / gray.shape[::-1]
    items = [m for r in seeds if (m := _measure(source, scale, r)) is not None]
    found = []
    for item in items:
        peers = [b for b in items if _compatible(item, b)]
        if len(peers) < 2:
            continue
        axes = np.stack([b["axis"] for b in peers])
        votes = (abs(axes @ axes.T) > 0.92).sum(1)
        if votes.max() < 2:
            continue
        leader = axes[votes.argmax()]
        axis = item["axis"]
        if abs(leader @ axis) <= 0.91:
            # A nearly symmetric set of wings can resemble a second body
            # axis. Use the other planes only to resolve this ambiguity.
            sign = axes @ leader
            aligned = abs(sign) > 0.92
            axis = np.sign(sign[aligned]) @ axes[aligned]
            axis = axis / np.linalg.norm(axis)
        parts = _parts(item, axis, size)
        if parts:
            found.append((item["box"], item["symmetry"], parts, len(peers) - 1))
    return found
