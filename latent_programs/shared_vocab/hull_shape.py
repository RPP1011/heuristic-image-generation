"""A low hull between two sections of independently detected rippled water."""

import cv2 as cv
import numpy as np

from .ripple_shape import combined


def chord(gray, top, bottom):
    """Find the widest well-supported horizontal interior between open ends."""
    h, w = gray.shape
    f = cv.GaussianBlur(gray.astype("f"), (3, 3), 0.7)
    left = np.median(f[:, : w // 6], axis=1)
    right = np.median(f[:, -w // 6 :], axis=1)
    delta = f - np.minimum(left, right)[:, None]
    low = delta < -15
    b = cv.morphologyEx(low.astype("u1"), cv.MORPH_CLOSE, np.ones((1, 5), "u1"))
    ys, xs = np.where(np.diff(np.pad(b, ((0, 0), (1, 1))), axis=1))
    spans = []
    for l, r, t in zip(xs[::2], xs[1::2], ys[::2], strict=True):
        d = r - l
        if (
            d < 22
            or l < 7
            or r > w - 7
            or t < max(0.16 * h, top - 2, 0.4 * d)
            or t + 0.23 * d > bottom
        ):
            continue
        cut = delta[t - round(0.11 * d) : t + round(0.16 * d) + 1, l:r]
        support = (cut < -15).mean()
        solid = (cut < -7).mean()
        score = d * support**1.5 * solid
        if support > 0.54:
            spans.append((score, l, r, t, -cut.mean()))
    if not spans:
        return
    score, x, end, y, contrast = max(spans)
    d = end - x
    if score < 25 or contrast < 52:
        return
    # The body must clear the surface above it. A tall swimmer or several
    # people side by side can also produce a dark horizontal cross-section.
    upper = delta[y - round(0.4 * d) : y - round(0.22 * d), x:end]
    if upper.mean() < -0.25 * contrast:
        return
    # Require continuous material through both ends of the chord. Two
    # disconnected dark patches can otherwise bridge a bright gap.
    body = delta[y - round(0.1 * d) : y + round(0.1 * d), x:end]
    if any(
        block.mean() > -0.63 * contrast for block in np.array_split(body, 6, axis=1)
    ):
        return
    mass = (delta[:, x:end] < -25).mean(axis=1)
    if mass[y] < 0.62:
        return
    above = np.flatnonzero(mass[:y] < 0.48)
    if not len(above):
        return
    crest = max(above[-1] + 1, y - 0.19 * d)
    below = np.flatnonzero(mass[y:] < 0.55)
    keel = min(y + below[0], y + 0.19 * d) if len(below) else y + 0.19 * d
    if keel - crest < 0.17 * d:
        return
    return float(score), x, end, y, crest, keel


def propose(gray, *, water=None):
    if water is None:
        water = combined(gray)
    if water is None:
        return
    fit = chord(gray, *water[:2])
    if fit is None:
        return
    score, x, r, y, top, base = fit
    d = r - x
    upper = top - 0.035 * d
    # Concave opening bounded by two upturned tips. Keep the lower
    # tapered side attached so it can also be inspected and moved alone.
    shell = np.array(
        [
            [x - 0.025 * d, upper],
            [x + 0.29 * d, top],
            [r - 0.25 * d, top],
            [r + 0.025 * d, upper],
            [r, y],
            [r - 0.10 * d, base - 0.025 * d],
            [r - 0.25 * d, base],
            [x + 0.18 * d, base - 0.02 * d],
            [x, y],
        ]
    )
    rail = y - 0.065 * d
    hull = np.vstack([[x, rail], [x + 0.5 * d, rail + 0.028 * d], [r, rail], shell[4:]])
    yield score, [("boat", shell), ("hull", hull)]
