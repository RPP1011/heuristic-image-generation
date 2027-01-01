"""Propose side-on sheep from a bright back, shaded belly and paired supports.

This narrow programmed rule needs a clear view of both ends of an animal
against similar ground. It does not resolve faces or distinguish the near
and far legs of each pair. All measurements use the input luminance alone.
"""

import cv2 as cv
import numpy as np

# The candidate spans columns 6 through 38. Its median back is on row 6.
_X, _Y = np.meshgrid(np.arange(-6, 39, dtype="f"), np.arange(-6, 37, dtype="f"))


def _backs(gray):
    """Separate touching animals at levels that leave the upper coat visible."""
    smooth = cv.GaussianBlur(gray, (3, 3), 0.7)
    for level in range(110, 231, 20):
        mask = (smooth > level).astype("u1")
        for q in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv.boundingRect(q)
            if (
                w < 19
                or not 0.15 * w <= h <= 0.86 * w
                or x == 0
                or x + w >= gray.shape[1]
                or y < 2
                or y + 0.65 * w >= len(gray)
                or len(q) >= 4.6 * w
                or cv.contourArea(q) <= 0.14 * w * h
            ):
                continue
            top = np.full(w, y + h)
            np.minimum.at(top, q[:, 0, 0] - x, q[:, 0, 1])
            center = top[w // 4 : -(w // 4)]
            back = int(np.median(center))
            if np.std(center) <= 0.065 * w and back - y <= 0.25 * w:
                yield x, back, top


def _belly(p):
    """Find a broad dark underside where shading gives way to lighter ground."""
    middle = p[:, 16:29]
    back = middle[7:10].mean(0)
    edge = back - middle[2:5].mean(0)
    if back.mean() < 155 or edge.mean() <= 40 or edge.min() <= 10:
        return
    # A single deep shadow must not pick the underside for the whole span.
    change = np.clip(middle[18:31] - middle[14:27], -55, 55)
    b = 16 + int(change.mean(1).argmax())
    if not 17 <= b <= 27:
        return
    shade = middle[b - 3 : b].mean(0)
    contrast = back - shade
    depth = contrast.mean()
    light = middle[b + 1 : b + 4].mean(0) - shade
    if depth <= 85 or contrast.min() <= 30 or light.mean() <= 10 or light.min() <= -8:
        return
    # Reject flat panels cut by a sudden step or intervening horizontal bands.
    core = middle[7:b]
    step = abs(np.diff(core.mean(1))).max()
    if step >= 0.26 * depth or abs(np.diff(core, axis=1)).mean() >= 0.12 * depth:
        return
    if np.maximum(np.diff(p[7 : b - 2, 13:32].mean(1)), 0).sum() >= 15:
        return
    # The top falls away at both ends. Near the belly, the haunches
    # must still be brighter than the shaded center.
    crown = p[6:11]
    ends = max(crown[:, 5:10].mean(), crown[:, -10:-5].mean())
    if crown[:, 12:33].mean() - ends <= 12:
        return
    lower = p[b - 3 : b]
    if min(lower[:, 6:12].mean(), lower[:, -12:-6].mean()) <= shade.mean() + 2:
        return
    return b, float(1 - step / depth)


def _ground(p, b):
    """Check for a continuous background past both sides and under the belly."""
    gap = p[b + 2 : b + 12, 16:29]
    means = [
        gap.mean(),
        p[b + 3 : b + 12, :5].mean(),
        p[b + 3 : b + 12, -5:].mean(),
        p[:5, 12:-12].mean(),
        p[b + 9 : b + 14, 6:-6].mean(),
    ]
    return np.std(means) < 14 and gap.std() < 21


def _supports(p, b):
    """Fit slim, nearly upright ridges. Either polarity is possible."""
    strip = p[b : b + 12]
    center = strip[:, 3:-3]
    responses = []
    for offset in (2, 3):
        left = strip[:, 3 - offset : -3 - offset]
        right = strip[:, 3 + offset : strip.shape[1] - 3 + offset]
        responses.append(np.minimum(center - left, center - right))
        responses.append(np.minimum(left - center, right - center))
    ridges = np.clip(responses, 0, 36)
    scores = ridges[:, :8].mean(1).max(0)
    indices = np.array([2 + scores[2:15].argmax(), 24 + scores[24:37].argmax()])
    # Reject a ridge whose center falls outside the body. It is often
    # part of a nearby slat or wheel, not attached to this silhouette.
    if indices[0] < 3 or indices[1] > 35:
        return
    strengths = scores[indices]
    # A ground texture that offers similar supports across the belly
    # (for instance a row of fence posts) is weak evidence.
    if (
        strengths.min() <= 6
        or strengths.max() <= 11
        or strengths.mean() <= scores[16:23].max() + 2
    ):
        return
    run = np.cumsum(ridges[:, :, indices] - 8, axis=1).max(0)
    lengths = np.clip(1 + run.argmax(0), 5, 12)
    return float(strengths.mean() / 36), list(zip(indices - 3, lengths))


def _parts(gray, x, y, top, b, supports):
    width = len(top) - 1
    unit = width / 32
    bottom = y + (b - 6) * unit
    # Measure the upper outline at the tips, shoulders and center.
    sites = np.rint(width * np.array([0, 0.12, 0.33, 0.67, 0.88, 1])).astype(int)
    # A dangling tip of the bright region can descend below the belly.
    # Keep this upper contour above the lower flank to prevent a fold.
    upper = np.column_stack([x + sites, np.minimum(top[sites], bottom - 5 * unit)])
    lower = [
        [x + width, bottom - 4 * unit],
        [x + width - 3 * unit, bottom],
        [x + 3 * unit, bottom],
        [x, bottom - 4 * unit],
    ]

    def bound(q):
        return np.clip(np.asarray(q) + 0.5, 0, gray.shape[::-1])

    parts = [("sheep", bound(np.vstack([upper, lower])))]
    for column, length in supports:
        cx = x + unit * column
        leg = np.array([[-2, -3], [2, -3], [1, length], [-1, length]])
        parts.append(("sheep_leg", bound([cx, bottom] + unit * leg)))
    return parts


def propose(gray, *, flank_check=_belly):
    """Yield a measured flank with two attached leg regions per accepted peak."""
    fits = []
    for x, y, top in _backs(gray):
        unit = (len(top) - 1) / 32
        patch = cv.remap(
            gray,
            x + _X * unit,
            y + _Y * unit,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")
        flank = flank_check(patch)
        if flank is None:
            continue
        b, smooth = flank
        if y + (b + 2) * unit >= len(gray) or not _ground(patch, b):
            continue
        legs = _supports(patch, b)
        if legs is None:
            continue
        strength, supports = legs
        fits.append(((smooth + strength) / 2, x, y, top, b, supports))

    accepted = []
    for score, x, y, top, b, supports in sorted(fits, key=lambda row: -row[0]):
        center = x + (len(top) - 1) / 2
        if any(
            abs(center - u) < 0.4 * w and abs(y - v) < 0.4 * w for u, v, w in accepted
        ):
            continue
        accepted.append((center, y, len(top)))
        yield score, _parts(gray, x, y, top, b, supports)
