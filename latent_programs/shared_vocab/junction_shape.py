"""Suspended signal housings at the scale where lenses are unresolved.

A thin arm must meet a compact upright shadow in open sky. An overhead
wire can support a pair of suspended heads. Require both in that case
because a single lamp hanging from a bracket looks similar.
"""

import cv2 as cv
import numpy as np

ARM = "Upright signal housing meeting a thin lateral arm against open sky"
WIRE = "Neighboring upright signal housings suspended from a shared thin wire"


def _boxes(g):
    h, w = g.shape
    for threshold in (72, 105, 145, 180):
        m = cv.threshold(g, threshold, 255, cv.THRESH_BINARY_INV)[1]
        # Strip narrow horizontal connections while preserving the vertical body.
        opened = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((3, 1), "u1"))
        for binary in (m, opened):
            _, _, stats, _ = cv.connectedComponentsWithStats(binary)
            x, y, a, b, s = stats.T
            keep = (
                (a >= 2)
                & (b >= 4)
                & (b <= 0.32 * h)
                & (a >= b * 0.24)
                & (a <= 0.60 * b)
                & (s >= 0.6 * a * b)
                & (x > a)
                & (x + 2 * a < w)
                & (y >= b * 0.45)
                & (y + 1.5 * b < h)
                & (y + b * 0.5 <= h * 0.76)
            )
            for q in stats[keep, :4]:
                yield tuple(q)


def _candidates(g):
    boxes = np.array(sorted(set(_boxes(g))))
    if not len(boxes):
        return
    x, y, a, b = boxes.T
    mid = g[y + b // 2, x + a // 2].astype(int)
    d1 = g[y - b // 4, x + a // 2] - mid
    d2 = g[y + b + b // 4, x + a // 2] - mid
    for x, y, a, b in boxes[(d1 > 20) & (d2 > 20)]:
        # Center the plate on (68,25), with edges at +/-5 and +/-10.
        M = np.array(
            [
                [a / 10, 0, x + 0.5 * a - 0.5 - 68 * a / 10],
                [0, b / 20, y + 0.5 * b - 0.5 - 25 * b / 20],
            ]
        )
        k = cv.warpAffine(
            g,
            M,
            (137, 51),
            flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")
        mid = k[17:34, 66:71].mean(axis=1)
        dark = mid.mean()
        if dark > 128 or mid.std() > 29:
            continue
        above = k[7:13, 64:73]
        below = k[38:44, 64:73]
        if (
            min(above.mean(), below.mean()) - dark < 27
            or max(above.std(), below.std()) > 21
        ):
            continue
        left = k[15:36, 54:60]
        right = k[15:36, 77:83]
        d = (
            np.array(
                [
                    np.partition(r.ravel(), int(r.size * 0.7))[int(r.size * 0.7)]
                    for r in (above, below, left, right)
                ]
            )
            - dark
        )
        if d.min() < 55 or d.mean() < 68:
            continue
        for sign, side in [(1, k), (-1, k[:, ::-1])]:
            fit = _arm(side, dark)
            if fit is None:
                continue
            tip, regularity = fit
            yield float(d.min() + regularity - 2 * mid.std()), (x, y, a, b), sign, tip


def _arm(k, dark):
    side = k[:, 78:133:2]
    # Both strips bordering the arm must be clear, including beyond the head.
    support = side[:, :14]
    if max(support[:8].std(), support[-8:].std()) > 6:
        return
    if side[:10].std() + side[-10:].std() > 22:
        return
    sky = np.partition(side, 40, axis=0)[40]
    contrast = sky[None, :] - side[10:41]
    profile = contrast.max(0)
    line = profile[:14]
    if line.min() < 15 or np.mean(profile > 17) < 0.70:
        return
    # A wire thinner than the head projects a shallower trough under blur.
    if (sky[:14] - line).mean() - dark < 25:
        return
    tip = contrast[:, :14].argmax(0) - 15
    if np.diff(tip).std() > 1.8 or tip.std() > 3:
        return
    span = (contrast[:, :14] > (line * 0.45)).sum(0).mean()
    attach = tip[:7].mean()
    if span > 14 or abs(attach) > 12:
        return
    # Verify the narrow connection where the arm meets the plate.
    row = round(25 + attach)
    if k[row - 4 : row + 5, 73:79].min(0).max() > sky[0] - 15:
        return
    cap = np.concatenate([k[1:10, 55:80].ravel(), k[-10:-1, 55:80].ravel()])
    if cap.std() > 16:
        return
    return float(attach), float(line.min() / (1 + tip.std()))


def _paired(gray, box, sign, tip, candidates):
    x, y, w, h = box
    for _, (u, v, a, b), other, level in candidates:
        if sign * other >= 0 or not 4 * max(w, a) < sign * (u - x) < 18 * max(w, a):
            continue
        if min(b, h) < 0.75 * max(b, h) or abs(y - v) > 0.3 * h:
            continue
        if abs(tip - level) >= 3:
            continue
        # Trace the intervening cable, including the gap between local fits.
        px = np.linspace(x + w * 0.5, u + a * 0.5, 32)[3:-3]
        py = np.linspace(y + h * (0.5 + tip / 20), v + b * (0.5 + level / 20), 32)[3:-3]
        support = np.rint(py - 0.5).astype(int)
        cols = np.rint(px - 0.5).astype(int)
        shift = max(2, round(0.35 * min(h, b)))
        rows = support + np.array([-shift, -1, 0, 1, shift])[:, None]
        strip = gray[rows.clip(0, len(gray) - 1), cols].astype(float)
        if np.mean(np.minimum(strip[0], strip[-1]) - strip[1:4].min(0) > 8) > 0.75:
            return True
    return False


def detect(gray, image=None):
    """Return distinct normalized housing outlines, without inventing unobserved lenses."""
    if min(gray.shape) < 32:
        return []
    options = sorted(_candidates(gray), key=lambda t: -t[0])
    kept = []
    found = []
    for score, box, sign, tip in options:
        x, y, w, h = box
        if any(abs(x - u) < w and abs(y - v) < h * 0.5 for u, v in kept):
            continue
        if abs(tip) > 6:
            if not _paired(gray, box, sign, tip, options):
                continue
            rule = WIRE
        else:
            rule = ARM
        poly = (
            np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            / gray.shape[::-1]
        )
        found.append(
            (
                score,
                [("traffic_light", poly)],
                rule,
                {"arm_height": round(0.5 + tip / 20, 3)},
            )
        )
        kept.append((x, y))
    return found
