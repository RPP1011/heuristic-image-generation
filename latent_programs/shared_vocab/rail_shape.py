"""Side-view trains from converging roof, sill, running gear and track.

A pair of long edges defines a local coordinate system. At each column,
height 0 means roof and 1 means ground contact. Lines at other heights
must point toward the same vanishing point, including those below the car.
The second test allows dark freight wagons against a bright background,
but checks the texture of the running gear and vertical panel seams.
"""

import cv2 as cv
import numpy as np


def _lines(gray):
    """Return (slope, ordinate at center, left, right) for long edges."""
    segments = cv.createLineSegmentDetector(cv.LSD_REFINE_NONE).detect(gray)[0]
    if segments is None:
        return np.empty((0, 4))
    w = gray.shape[1]
    x, y, u, v = segments.reshape(-1, 4).T
    dx, dy = u - x, v - y
    use = (abs(dx) > 0.2 * w) & (abs(dy) < 0.6 * abs(dx))
    slope = dy[use] / dx[use]
    y0 = y[use] + slope * (w / 2 - x[use])
    return np.c_[slope, y0, np.minimum(x, u)[use], np.maximum(x, u)[use]]


def _pairs(lines, shape):
    height, w = shape
    _, y, left, right = lines.T
    base = lines[(y > height * 0.5) & (y < height * 0.95) & (right - left > w * 0.29)]
    roof = lines[(y > height * 0.03) & (y < height * 0.62) & (right - left > w * 0.23)]
    if not len(base) or not len(roof):
        return
    kt, yt, xt, ut = np.tile(roof, (len(base), 1)).T
    kb, yb, xb, ub = np.repeat(base, len(roof), axis=0).T
    h = yb - yt
    spread = kb - kt
    perspective = abs(spread) * w / np.maximum(1, h)
    x0 = np.minimum(xt, xb)
    x1 = np.maximum(ut, ub)
    ok = (
        (h > max(16, 0.16 * height))
        & (h < 0.68 * height)
        & (perspective > 0.5)
        & (perspective < 2.36)
        & (abs(kb + kt) < 0.22 + abs(spread) * 0.82)
        & (kt * spread < 0.018)
        & (kb * spread > -0.029)
        & (x1 - x0 > w * 0.54)
    )
    if ok.any():
        return np.stack(
            (kt, yt, kb, yb, x0, x1, (ut - xt) / w, (ub - xb) / w, perspective), axis=1
        )[ok]


def _strip(gray, pairs, x, levels):
    kt, yt, kb, yb = pairs[:, :4].T
    rel = x - gray.shape[1] / 2
    top = yt[:, None] + kt[:, None] * rel
    base = yb[:, None] + kb[:, None] * rel
    valid = (top > 1) & (base < gray.shape[0] - 1) & (base - top > 9)
    y = top[:, None, :] + levels[None, :, None] * (base - top)[:, None, :]
    u = np.broadcast_to(x[:, None, :], y.shape)
    width = y.shape[2]
    patch = cv.remap(
        gray,
        u.astype("f").reshape(-1, width),
        y.astype("f").reshape(-1, width),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return patch.reshape(y.shape).astype("f"), valid


def _freight(gray, pairs):
    """Wagon sides may have no windows. Check support across the whole frame."""
    w = gray.shape[1]
    z, v = _strip(gray, pairs, np.arange(w)[None, :], np.arange(-3, 27) / 20)
    sky = z[:, :2].mean(1) - z[:, 5:11].mean(1)
    ground = z[:, 25:28].mean(1) - z[:, 19:23].mean(1)
    seams = abs(np.diff(z[:, 4:18], axis=2).mean(1))
    wheels = abs(np.diff(z[:, 18:23], axis=2)).mean(1)
    body = z[:, 4:23].mean(1)

    def fraction(mask):
        return (v[:, : mask.shape[1]] & mask).mean(1)

    vertical = fraction(seams > 28)
    texture = fraction(wheels > 10)
    both = (sky > 30) & (ground > 20)
    score = (
        fraction(sky > 30)
        + fraction(ground > 20)
        + fraction(both)
        + fraction(both & (body < 120))
        + texture
        + vertical
        + np.clip((v * sky).mean(1) / 200, 0, 0.5)
    )
    # A nearly level base also occurs on overpasses. In that case
    # require repeated dark/light divisions spanning the wagon height.
    kt, kb = pairs[:, 0], pairs[:, 2]
    # A bus may have two textured wheels, separated by smooth panels.
    # A train's running gear has dense detail along much of its length.
    detail = abs(np.diff(z, axis=2))
    rolling = (detail[:, 17:23].mean(1) > detail[:, 4:16].mean(1)).mean(1)
    ok = (
        (rolling > 0.44)
        & ((kt * kb < 0) & (abs(kb) > 0.04) | (vertical > 0.08))
        & (texture > 0.25)
        & (wheels.mean(1) > 9)
        & (score > 3.8)
    )
    return np.where(ok, score, 0.0)


def _scores(gray, lines, pairs):
    kt, yt, kb, yb, x0, x1, roof, base, perspective = pairs.T
    height, w = gray.shape
    h = yb - yt
    # Any stripe parallel to the body in 3D must have the corresponding
    # slope after projection. Test one belt and additional lines below.
    k, y, x, u = lines.T
    level = (y[:, None] - yt) / h
    error = k[:, None] - (kt + (kb - kt) * level)
    quality = (
        np.exp(-((error / (0.036 + 0.072 * abs(kb - kt))) ** 2)) * (u - x)[:, None] / w
    )
    rails = quality * ((level > 1.08) & (level < 2.2))
    belts = quality * ((level > 0.11) & (level < 0.87))
    x = x0[:, None] + (x1 - x0)[:, None] * np.linspace(0.01, 0.99, 64)
    z, inside = _strip(gray, pairs, x, np.arange(-2, 34) / 28)
    running = z[:, 24:30].mean(1)
    ground = z[:, 32:36].mean(1)
    upper = z[:, 7:16].mean(1)
    contact = (ground > running + 12).mean(1)
    separation = (upper > running + 12).mean(1)
    contrast = (ground - running).mean(1)
    dark = running.mean(1)
    upper_light = z[:, 5:21].mean((1, 2)) - dark
    dx = abs(np.diff(z, axis=2))
    side_texture = dx[:, 6:16].mean((1, 2))
    gear_texture = dx[:, 23:28].mean((1, 2))
    edges = abs(np.diff(z, axis=1)).mean(2)
    crown = edges[:, :5].max(1)
    sill = edges[:, 26:33].max(1)
    stripe = edges[:, 8:23].max(1)
    support = inside.mean(1)
    ok = (
        (perspective < 1.95)
        & (abs(kb) > 0.052)
        & (support > 0.75)
        & (side_texture > 5.5)
        & (gear_texture > 3.5)
        & (h > 0.19 * height)
        & (dark < 90)
        & (contrast > 25)
        & (contact > 0.875)
        & (upper_light > 15)
        & (separation > 0.64)
        & (stripe > 12)
    )
    score = (
        roof
        + base
        + (x1 - x0) / w
        + rails.max(0)
        + belts.max(0)
        + np.minimum(perspective, 1) * 0.8
        + contact
        + separation
    )
    score += (
        np.minimum(0.4, crown / 120)
        + np.minimum(0.4, stripe / 110)
        + np.minimum(0.25, sill / 220)
        + np.minimum(0.3, rails.sum(0) * 0.2)
    )
    # A continuous belt or a rail must corroborate the pair; a wheel
    # shadow interrupted by broad, light patches fits a bus better.
    ok &= np.maximum(rails.max(0), belts.max(0)) > 0.45
    ok &= (running.std(1) < 30) | (contact > 0.95)
    best = np.where(ok & (score > 6.65), score, 0.0)
    cargo = np.zeros(len(pairs))
    if not best.any():
        possible = (
            (perspective > 0.78)
            & (abs(kt) > 0.095)
            & (abs(kb) < abs(kt) * 0.95)
            & (support > 0.67)
            & (gear_texture > 6)
            & (dark < 155)
            & (contrast > 20)
            & (contact > 0.53)
            & (crown > 9)
        )
        if possible.any():
            cargo[possible] = _freight(gray, pairs[possible])
    return best, cargo


def _polygon(shape, pair, x0, x1, r, t):
    kt, yt, kb, yb = pair[:4]
    h, w = shape
    q = np.array([(x0, r), (x1, r), (x1, t), (x0, t)], dtype=float)
    x = q[:, 0] - w / 2
    q[:, 1] = np.clip(yt + kt * x + q[:, 1] * (yb - yt + (kb - kt) * x), 0, h - 1)
    return q


def _windows(z):
    """Group measured, enclosed apertures at the same height. Never fill gaps."""
    best = []
    for lum in (65, 95, 125, 155):
        fg = (z < lum).astype("u1")
        _, _, stats, _ = cv.connectedComponentsWithStats(fg)
        boxes = []
        for x, y, w, h, pixels in stats[1:]:
            if not (
                3 <= w <= 28
                and 5 <= h <= 16
                and 3 <= y <= 17
                and y + h <= 25
                and 1 <= x
                and x + w < len(z[0]) - 1
                and pixels >= 0.66 * w * h
            ):
                continue
            roi = z[y : y + h, x : x + w].mean()
            border = (
                z[y - 2 : y, x : x + w].mean(),
                z[y + h : y + h + 2, x : x + w].mean(),
                z[y : y + h, x - 1].mean(),
                z[y : y + h, x + w].mean(),
            )
            if min(border) - roi > 19:
                boxes.append((x, y, w, h))
        for _, ry, _, rh in boxes:
            group = [
                (x, y, w, h)
                for x, y, w, h in boxes
                if abs(y - ry) <= 3 and abs(y + h - ry - rh) <= 3
            ]
            if len(group) > len(best):
                best = group
    return best if len(best) >= 3 else []


def _parts(gray, pair, x0, x1):
    x = np.arange(int(np.ceil(x0)), int(x1) + 1)
    if len(x) < 24:
        yield "train", _polygon(gray.shape, pair, x0, x1, 0, 1)
        return
    strip, _ = _strip(gray, pair[None], x[None], np.arange(40) / 40)
    z = strip[0]
    # Long edges can continue beyond the near end onto a platform.
    # Check for a sustained onset of the lower dark chassis.
    if x0 > 0 or x1 < gray.shape[1] - 1:
        upper = z[6:26].mean(0)
        low = z[28:38].mean(0)
        reverse = pair[0] < pair[2]
        if reverse:
            upper, low = upper[::-1], low[::-1]
        support = upper - low
        width = min(32, len(x) // 4)
        if width > 8:
            offset = np.arange(7, width)
            smoothed = np.convolve(support, np.ones(7) / 7, "valid")
            change = smoothed[offset] - smoothed[offset - 7]
            rise = int(offset[np.argmax(change)])
            if max(change) > 29 and smoothed[rise] > 32 and support[:rise].mean() < 25:
                if reverse:
                    x1 = x[-rise]
                    z = z[:, :-rise]
                else:
                    x0 = x[rise]
                    z = z[:, rise:]
                    x = x[rise:]
    yield "train", _polygon(gray.shape, pair, x0, x1, 0, 1)
    # Locate the strongest sustained drop above the contact line.
    drops = z[24:35] - z[27:38]
    j = int(np.argmax((drops > 24).mean(1)))
    if (drops[j] > 24).mean() > 0.67 and z[j + 27 :].mean() < 82:
        yield (
            "train_undercarriage",
            _polygon(gray.shape, pair, x0, x1, (j + 26) / 40, 1),
        )
    for u, v, w, h in _windows(z):
        yield (
            "train_window",
            _polygon(gray.shape, pair, x[0] + u, x[0] + u + w, v / 40, (v + h) / 40),
        )


def propose(gray):
    """Yield at most one side-view train and supported parts, in input pixels."""
    if gray.ndim != 2 or gray.shape[1] < max(48, gray.shape[0] * 0.8):
        return
    lines = _lines(gray)
    pairs = _pairs(lines, gray.shape)
    if pairs is None:
        return
    passenger, freight = _scores(gray, lines, pairs)
    if passenger.any():
        j = int(passenger.argmax())
        left, right = np.clip(pairs[j, 4:6], 0, gray.shape[1] - 1)
        score = 0.8 + 0.1 * (passenger[j] - 6.65)
    elif freight.any():
        j = int(freight.argmax())
        left, right = 0, gray.shape[1] - 1
        score = 0.78 + 0.1 * (freight[j] - 3.8)
    else:
        return
    yield min(0.97, float(score)), list(_parts(gray, pairs[j], left, right))
