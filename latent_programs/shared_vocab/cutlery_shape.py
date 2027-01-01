"""Look for a projected opening above two walls ending in a curved base.

Each opening must be stable across several independent boundary contours.
Only a small subset of upright cups meet this strict side-view test.
"""

import cv2 as cv
import numpy as np

RULE = "stable oblique opening, paired sides and curved base"


def resized(rgb):
    """Retain fine edge detail in source photos while limiting work."""
    h, w = rgb.shape[:2]
    if max(h, w) > 325:
        z = 325 / max(h, w)
        rgb = cv.resize(rgb, None, fx=z, fy=z, interpolation=cv.INTER_AREA)
    return rgb


def rings(rgb):
    """Fit ellipses at intensity crossings. Deduplicate the same pixel fit."""
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    g = cv.GaussianBlur(g, (3, 3), 0.65)
    masks = [cv.Canny(g, 35, 85)] + [
        cv.threshold(g, t, 255, cv.THRESH_BINARY)[1] for t in range(32, 247, 22)
    ]
    seeds = {}
    for m in masks:
        for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            if len(c) < 22:
                continue
            x, y, w, h = cv.boundingRect(c)
            if w < 11 or h < 5 or not 0.12 * w < h < 0.82 * w or len(c) > 4 * (h + w):
                continue
            if (
                x < 1
                or x + w > g.shape[1] - 1
                or y < 1
                or y + h / 2 + 0.75 * w > len(g)
            ):
                continue
            area = abs(cv.contourArea(c))
            if m is not masks[0] and area < 0.47 * w * h:
                continue
            ch = cv.convexHull(c)
            if len(ch) < 6:
                continue
            (u, v), (a, b), t = cv.fitEllipse(ch)
            if not 0.16 * b < a < 0.76 * b or abs(t - 90) > 26:
                continue
            if (
                b < 11
                or a < 4.4
                or b > 1.16 * w
                or not 0.62 < cv.contourArea(ch) / a / b < 0.91
            ):
                continue
            t = np.deg2rad(t - 90)
            dx, dy = (c[:, 0] - [u, v]).T
            cs, sn = np.cos(t), np.sin(t)
            rho = np.hypot((dx * cs + dy * sn) * 2 / b, (dy * cs - dx * sn) * 2 / a)
            err = abs(rho - 1).mean()
            if err > 0.14:
                continue
            k = tuple(round(z) for z in [u, v, a, b])
            if k not in seeds or seeds[k][-1] > err:
                seeds[k] = [u, v, b / 2, a / 2, t, err]
    return list(seeds.values())


def measure(rgb, seeds):
    """For each aperture compare possible wall inclinations and foot heights."""
    if len(seeds) == 0:
        return []
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    x, y, r, h, t, err = np.array(seeds).T
    h /= r
    co = np.cos(t)
    sn = np.sin(t)
    row = np.arange(len(x))

    def read(u, v):
        u, v = np.broadcast_arrays(u, v)
        a = u * r[:, None]
        b = v * r[:, None]
        xx = x[:, None] + a * co[:, None] - b * sn[:, None]
        yy = y[:, None] + b * co[:, None] + a * sn[:, None]
        return cv.remap(
            g,
            xx.astype("f"),
            yy.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")

    theta = np.arange(48) * np.pi / 24

    def band(radius):
        return read(np.cos(theta) * radius, np.sin(theta) * h[:, None] * radius)

    low = band(0.79)
    core = band(0.52)
    outside = band(1.24)
    lip = band(1.0)
    ridge = np.maximum(lip, band(1.11)) - np.maximum(low, outside)
    contrast = np.maximum(
        abs(low - outside), np.maximum(abs(lip - outside), abs(low - lip))
    )
    rim = np.minimum(1, contrast / 42).reshape(-1, 6, 8).mean(2)
    texture = abs(np.diff(core, axis=1)).mean(1)
    rimscore = (
        rim.mean(1)
        + 0.45 * rim.min(1)
        + 0.5 * np.clip(ridge / 45, -0.5, 1).mean(1)
        - err * 2.5
    )
    # gather evidence on both sides and below
    widths = np.array([0.99, 1.08, 1.17, 1.26])
    slopes = np.array([-0.18, -0.10, -0.05, 0, 0.04])
    dy = np.arange(1, 34) / 8
    dx = widths[:, None, None] + slopes[:, None] * dy
    v = np.broadcast_to(dy, dx.shape).ravel()
    u = dx.ravel()

    def support(sign):
        a, b = read(sign * (u - 0.09), v), read(sign * (u + 0.09), v)
        c, d = read(sign * (u - 0.22), v), read(sign * (u + 0.22), v)
        r = (
            np.clip(abs(a - b) / 40, 0, 1)
            - np.clip((abs(a - c) + abs(b - d)) / 90, 0, 1) * 0.42
        )
        return np.cumsum(
            r.reshape(len(x), len(widths) * len(slopes), -1), axis=2
        ) / np.arange(1, len(dy) + 1)

    left, right = support(-1), support(1)
    flank = (left + right) * 0.5 + np.minimum(left, right) * 0.6
    z = np.arange(10, 32)
    idx = flank[:, :, z].argmax(1)
    ri = row[:, None]
    evidence = flank[ri, idx, z]
    top = widths[idx // len(slopes)]
    bottom = top + slopes[idx % len(slopes)] * dy[z]
    ang = np.arange(-0.84, 0.85, 0.12)

    def base(delta):
        uu = bottom[:, :, None] * ang
        vv = (
            dy[z][None, :, None]
            + delta
            + np.sqrt(1 - ang**2) * h[:, None, None] * bottom[:, :, None]
        )
        return read(uu.reshape(len(x), -1), vv.reshape(len(x), -1)).reshape(uu.shape)

    bb = base(0.11) - base(-0.11)
    foot = np.abs(np.clip(bb / 38, -1, 1).mean(2))
    sym = abs(left[ri, idx, z] - right[ri, idx, z])
    total = foot * 0.86 + evidence - 0.2 * sym
    best = total.argmax(1)
    scores = total[row, best] + rimscore * 0.67
    stats = np.column_stack(
        [
            scores,
            dy[z][best],
            top[row, best],
            bottom[row, best],
            evidence[row, best],
            foot[row, best],
            texture,
        ]
    )
    return stats


def construct(seed, s):
    """Give the cup, rim and opening their own outlines in camera coordinates."""
    x, y, r, h, t, _ = seed
    _, dy, a, b = s[:4]

    def semi(theta, k, v):
        u = np.cos(theta) * r * k
        w = np.sin(theta) * h * k + v * r
        return np.column_stack(
            [u * np.cos(t) - w * np.sin(t), w * np.cos(t) + u * np.sin(t)]
        ) + [x + 0.5, y + 0.5]

    angles = np.linspace(0, np.pi, 6)
    ring = np.arange(12) * np.pi / 6
    return (
        np.vstack([semi(angles + np.pi, a, 0), semi(angles, b, dy)]),
        semi(ring, a, 0),
        semi(ring, min(0.92, a * 0.87), 0),
    )


def stable(seeds):
    """Small thresholds can shift a genuine rim slightly. Centers and axes should persist."""
    if len(seeds) < 3:
        return
    u, v, a, b, angle, ex = np.asarray(seeds).T
    for seed in seeds:
        x, y, r, h, t, err = seed
        if r < 8 or err > 0.08 or not 0.36 <= h / r <= 0.60:
            continue
        inside = (
            (abs(t - angle) < 0.13) & (abs(r - a) < 0.24 * r) & (abs(h - b) < 0.48 * h)
        )
        near = inside & (np.hypot((x - u) / r, (y - v) / h) < 0.34) & (ex < 0.105)
        if near.sum() >= 3:
            yield seed


def wall(rgb, s, fit, opts):
    """Reject a stack of disks, or strong horizontal breaks through the wall."""
    x, y, r, h, t, _ = s
    _, d, A, B = fit[:4]
    u, v, a, b, ang, _ = np.array(opts).T
    near = (abs(ang - t) < 0.27) & (abs(a - r) < 0.32 * r) & (abs(b - h) < 0.5 * h)
    below = (
        near
        & (abs(u - x) < 1.0 * r)
        & (abs(v - y) > 1.0 * r)
        & (abs(v - y) < (d + 0.5) * r)
    )
    if below.sum() > 1:
        return False
    dx = np.linspace(-1.48, 1.48, 41)
    dy = np.linspace(0.1, 0.9, 23)[:, None]
    xx = dx * (A * (1 - dy) + B * dy) * r
    yy = d * dy * r + h * (np.sqrt(np.maximum(0, 1 - dx * dx)) * A)
    src = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    m = cv.remap(
        src,
        (x + xx * np.cos(t) - yy * np.sin(t)).astype("f"),
        (y + yy * np.cos(t) + xx * np.sin(t)).astype("f"),
        cv.INTER_LINEAR,
    ).astype(float)
    ins = m[:, 11:30]
    return np.std(ins.mean(1)) < 40 and abs(np.diff(ins, axis=0)).mean(1).max() < 40


def select(rgb, seeds):
    """Require a sufficiently tall cylinder, rejecting shallow dishes and pointed cones."""
    candidates = list(stable(seeds))
    evidence = measure(rgb, candidates)
    found = []
    centers = []
    for fit, seed in sorted(
        zip(evidence, candidates, strict=True), key=lambda row: -row[0][0]
    ):
        score, distance, upper, lower, sides, base, variation = fit
        if not 1.45 <= distance <= 2.95 or not 0.55 <= lower / upper <= 1.08:
            continue
        if (
            abs(seed[4]) > 0.35
            or sides < 0.45
            or base < 0.50
            or variation > 8
            or score < 1.75
        ):
            continue
        if not wall(rgb, seed, fit, seeds):
            continue
        x, y, r = seed[:3]
        if any(np.hypot(x - u, y - v) < max(r, w) for u, v, w in centers):
            continue
        centers.append((x, y, r))
        body, lip, opening = construct(seed, fit)
        parts = [
            (role, np.clip(poly / rgb.shape[1::-1], 0, 1))
            for role, poly in [
                ("cup", body),
                ("cup_rim", lip),
                ("cup_opening", opening),
            ]
        ]
        found.append(
            (
                float(score),
                parts,
                RULE,
                {
                    "wall_support": round(float(sides), 4),
                    "base_support": round(float(base), 4),
                },
            )
        )
    return found


def detect(gray, image=None):
    """Use the unpadded view. Source detail is optional."""
    if min(gray.shape) < 18:
        return []
    rgb = resized(image if image is not None else cv.cvtColor(gray, cv.COLOR_GRAY2RGB))
    return select(rgb, rings(rgb))
