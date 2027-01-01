"""Infer a broad canopy from an enclosed surface, segmented valance and ribs."""

import cv2 as cv
import numpy as np


def _sheets(gray):
    sm = cv.GaussianBlur(gray, (3, 3), 0.7)
    for cut in [70, 95, 125, 155, 195]:
        yield sm < cut
        yield sm > cut


def _regions(gray):
    # Closing joins ribs. Opening removes narrow supports from the boundary.
    h, w = gray.shape
    prev = []
    for sheet in _sheets(gray):
        mask = cv.morphologyEx(
            sheet.astype("u1"), cv.MORPH_CLOSE, np.ones((3, 3), "u1")
        )
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 7), "u1"))
        for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, u, v = cv.boundingRect(contour)
            if (
                u < max(0.27 * w, 40)
                or y > 0.52 * h
                or not 0.2 * u < v < min(0.98 * u, 0.73 * h)
            ):
                continue
            if y + v > 0.92 * h:
                continue
            hull = cv.convexHull(contour)
            area = cv.contourArea(hull)
            extent = area / (u * v)
            solidity = cv.contourArea(contour) / area
            if extent < 0.52 or solidity < 0.76:
                continue
            if any(
                abs(x - a) + abs(u - b) + abs(y - c) + abs(v - d) < 7
                for a, b, c, d in prev
            ):
                continue
            prev.append((x, u, y, v))
            yield (x, y, u, v, extent, solidity), hull, sheet


def _grid():
    # Probe a 9x9 lattice of hubs, with 12 samples along each elliptical ray.
    angles = np.arange(72) * np.pi / 36
    dx = np.cos(angles)
    dy = np.sin(angles)
    radii = np.linspace(0.10, 0.39, 12)
    x, y = np.meshgrid(np.arange(-0.18, 0.191, 0.045), np.arange(-0.22, 0.221, 0.055))
    X = x.ravel()[:, None, None] + 0.5 + dx[None, :, None] * radii
    Y = y.ravel()[:, None, None] + 0.5 + dy[None, :, None] * radii
    return (X.astype("f"), Y.astype("f"))


MX, MY = _grid()


def _spokes(gray, x, y, u, v):
    coords = np.stack([MX * u + x, MY * v + y], -1)
    rays = (
        cv.remap(gray, coords.reshape(-1, 12, 2), None, cv.INTER_LINEAR)
        .reshape(MX.shape)
        .astype("f")
    )
    # spoke contrast to both sides
    left = np.roll(rays, 2, axis=1)
    right = np.roll(rays, -2, axis=1)
    diff = np.minimum(left, right) - rays
    both = np.maximum(
        np.clip(diff / 12, -1, 1).mean(2),
        np.clip((rays - np.maximum(left, right)) / 12, -1, 1).mean(2),
    )
    reduced = np.where(
        (both >= np.roll(both, 1, axis=1)) & (both > np.roll(both, -1, axis=1)), both, 0
    )
    hits = np.sort(reduced, axis=1)[:, -8:]
    score = np.maximum(0, hits - 0.2).sum(1)
    j = score.argmax()
    return [score[j], sum(hits[j] > 0.55), score.mean(), j]


def _pole(gray, x, y, u, v):
    # Uninterrupted narrow contrast extending down from inside the fabric.
    start = y + round(0.45 * v)
    end = min(y + v + round(0.26 * u), len(gray))
    if end - y - v < 0.09 * u:
        return [0, 0, 0, 0]
    a = round(0.27 * u)
    b = round(0.73 * u)
    f = gray[start:end, x : x + u].astype("f")
    best = [0, 0, 0, 0]
    for width in (round(0.036 * u), round(0.065 * u)):
        center = f[:, a:b]
        left = f[:, a - width : b - width]
        right = f[:, a + width : b + width]
        ridge = np.minimum(center - left, center - right)
        valley = np.minimum(left - center, right - center)
        resp = np.hstack((ridge, valley))
        score = np.clip(resp / 20, -1, 1)
        cut = y + v - start
        up = score[:cut].mean(0)
        low = score[cut:].mean(0)
        index = (up + low).argmax()
        result = [
            up[index] + low[index],
            up[index],
            low[index],
            (a + index % (b - a)) / u,
        ]
        if result[0] > best[0]:
            best = result
    return best


def _scallops(q, sheet, x, y, u, v):
    mask = cv.fillPoly(np.zeros((v, u), "u1"), [(q - [x, y]).astype("i4")], 1).astype(
        bool
    )
    strip = mask & sheet[y : y + v, x : x + u]
    foot = (strip * np.arange(1, v + 1)[:, None]).max(0).astype("f")
    avg = np.convolve(foot, [0.15, 0.7, 0.15], "same")
    w = round(0.08 * u)
    depth = np.minimum(np.roll(avg, w), np.roll(avg, -w)) - avg
    peaks = np.where(
        (avg <= np.roll(avg, -1))
        & (avg < np.roll(avg, 1))
        & (depth > 0.14 * v)
        & (avg > 0.41 * v)
    )[0]
    cuts = peaks[(peaks > w) & (peaks < u - w)]
    if len(cuts) < 3:
        return [0.0, 1.0, 0.0]
    gaps = np.diff(cuts)
    return [len(cuts), gaps.std() / gaps.mean(), gaps.mean() / u]


def _measures(gray):
    for desc, hull, sheet in _regions(gray):
        x, y, u, v, _extent, solidity = desc
        if (
            u < 0.44 * gray.shape[1]
            or v > 0.6 * u
            or v < 23
            or u < 46
            or solidity < 0.83
        ):
            continue
        yield (
            hull,
            np.array(
                [*desc, *_pole(gray, x, y, u, v), *_scallops(hull, sheet, x, y, u, v)]
            ),
        )


def _long_post(image, x, y, u, v, hub):
    # A long pole has stable chromaticity and contrast with both flanks.
    if image is None or image.ndim != 3:
        return False
    start = y + round(v * 0.7)
    end = min(len(image), start + round(0.45 * u))
    if end - start < 0.31 * u:
        return False
    field = image[start:end].astype("f")
    pos = round(x + u * hub)
    side = round(u * 0.09)
    axis = np.arange(pos - side, pos + side)
    mid = field[:, axis]
    spread = np.linalg.norm((mid - mid.mean(2, keepdims=True)).std(0), axis=1)
    for radius in (0.04, 0.075):
        dev = round(u * radius)
        dist = np.minimum(
            np.linalg.norm(mid - field[:, axis - dev], axis=2),
            np.linalg.norm(mid - field[:, axis + dev], axis=2),
        )
        if np.any(((dist > 32).mean(0) > 0.85) & (spread < 14)):
            return True
    return False


def _shaft(gray, x, y, u, v, at):
    base = y + v
    c = round(x + u * at)
    z = gray[base : min(len(gray), base + round(0.6 * u)), :].astype("f")
    a = round(u * 0.028)
    if len(z) < 0.16 * u:
        return
    resp = np.maximum(
        np.minimum(z[:, c] - z[:, c - a], z[:, c] - z[:, c + a]),
        np.minimum(z[:, c - a] - z[:, c], z[:, c + a] - z[:, c]),
    )
    interrupted = np.where(
        np.convolve((resp > 4).astype("f"), np.ones(7), "valid") < 2
    )[0]
    length = int(interrupted[0]) if len(interrupted) else len(z)
    if 0.15 * u < length < 0.58 * u and (resp[:length] > 4).mean() > 0.60:
        return np.array(
            [
                [c - 0.5, base - v * 0.44],
                [c + 1.5, base - v * 0.44],
                [c + 1.5, base + length],
                [c - 0.5, base + length],
            ]
        )


def detect(gray, image=None):
    """Propose large umbrellas from 160-pixel grayscale and optional RGB evidence."""
    if min(gray.shape) < 23:
        return []
    if image is not None and image.shape[:2] != gray.shape:
        image = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    results = []
    for hull, d in _measures(gray):
        x, y, u, v = map(int, d[:4])
        extent, solid, total, up, down, at, ngap, regular, pitch = d[4:]
        shaft = None
        if (
            ngap >= 3
            and regular < 0.22
            and 0.10 < pitch < 0.32
            and up > 0.62
            and down > 0.44
        ):
            rule = "regular scalloped edge and continuous support"
            fit = total
            info = {"scallops": int(ngap), "spacing_variation": float(regular)}
        else:
            if y == 0:
                if u < 0.65 * gray.shape[1] or solid < 0.85:
                    continue
            elif x == 0 or extent > 0.85 or solid < 0.89 or up < 0.45:
                continue
            fit, count, noise, cell = _spokes(gray, x, y, u, v)
            hub = 0.5 + (cell % 9 - 4) * 0.045
            if count < 2 or abs(hub - 0.5) > 0.06 or abs(cell // 9 - 4) > 2:
                continue
            if y == 0:
                if (
                    fit < 1.6
                    or fit < 3.4 * noise
                    or cell // 9 < 4
                    or not _long_post(image, x, y, u, v, hub)
                ):
                    continue
            else:
                if fit < 1.1 or fit < 4 * noise or abs(hub - at) > 0.07:
                    continue
                if count >= 4:
                    shaft = _shaft(gray, x, y, u, v, at)
            rule = "converging ribs and aligned central support"
            info = {"ribs": int(count), "hub": float(hub)}
        q = cv.approxPolyDP(hull, max(1.0, 0.014 * u), True)[:, 0]
        if len(q) > 12:
            q = cv.approxPolyDP(hull, 0.026 * u, True)[:, 0]
        if not 4 <= len(q) <= 12:
            continue
        parts = [("umbrella", q / gray.shape[::-1])]
        if shaft is not None:
            parts.append(("umbrella_shaft", shaft / gray.shape[::-1]))
        results.append((float(fit), parts, rule, info))
    return sorted(results, key=lambda s: -s[0])
