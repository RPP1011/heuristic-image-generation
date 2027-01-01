"""Find analog dials and the hands visible on their faces.

A circular face projects to an ellipse. Sample the radii in its own axes
so that markings on oblique faces still have a twelve-fold angular rhythm.
No time of day or assignment of hour and minute is inferred.
"""

import cv2 as cv
import numpy as np


def _rims(gray):
    # Sweep both polarities of a local boundary. Filled faces can have gaps
    # where hands, numerals or tick marks touch the case.
    for level in (None, 35, 65, 95, 125, 155, 185, 215):
        if level is None:
            mask = cv.Canny(gray, 40, 120)
        else:
            mask = cv.threshold(gray, level, 255, cv.THRESH_BINARY)[1]
        contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]
        for contour in contours:
            if len(contour) < 22:
                continue
            _, _, w, h = cv.boundingRect(contour)
            if h < 9 or w < 5 or not 0.3 < w / h < 1.9:
                continue
            area = cv.contourArea(contour)
            if area < 0.52 * w * h:
                continue
            (x, y), (a, b), degrees = cv.fitEllipse(contour)
            if a < 5 or b < 8.5 or a < 0.32 * b:
                continue
            if 0.80 < area / (a * b * np.pi / 4) < 1.1:
                yield x + 0.5, y + 0.5, a, b, degrees


def _circle(a):
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


_ANGLE = np.pi / 48
_UNIT = _circle(np.arange(96) * _ANGLE)
_POLY = _UNIT[::8]


def _axes(cases):
    angle = np.deg2rad(cases[:, 4])
    x, y = np.cos(angle), np.sin(angle)
    rot = np.stack([x, -y, y, x], axis=1).reshape(-1, 2, 2)
    return (rot * (cases[:, None, 2:4] / 2)) @ rot.transpose(0, 2, 1)


def _polar(gray, centers, axes):
    offsets = _UNIT[None] @ axes
    radii = np.arange(25)[None, :, None, None] / 20
    coords = (centers[:, None, None, :] - 0.5) + radii * offsets[:, None]
    return (
        cv.remap(
            gray,
            coords.reshape(-1, 96, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(-1, 25, 96)
        .astype("f")
    )


def _measure(p, *, broad=False):
    center = np.median(p[:, 6:11], axis=(1, 2))
    outer = np.median(p[:, 21:23], axis=(1, 2))
    polarity = np.sign(center - outer)
    f = (center[:, None, None] - p) * polarity[:, None, None]
    edge = f[:, 22:24].mean(1) - f[:, 17:19].mean(1)
    rim = np.percentile(edge, 20, axis=1)
    core = np.median(np.abs(f[:, 5:11]), axis=(1, 2))
    pivot = f[:, :2].mean((1, 2))

    # A hand must extend from the pivot along a narrow path, with less
    # contrast on its left and right. Suppress the first peak before
    # searching for a second stroke.
    stroke = f[:, 4:12]
    avg = stroke.mean(1)
    flank = (np.roll(avg, 8, axis=1) + np.roll(avg, -8, axis=1)) * 0.5
    strength = 0.6 * avg + 0.4 * stroke.min(1) - np.maximum(flank, 0) * 0.7
    inds = np.arange(len(f))
    j = strength.argmax(1)
    h = strength[inds, j]
    gap = np.abs((np.arange(96) - j[:, None] + 48) % 96 - 48)
    second = np.where(gap < 10, -np.inf, strength)
    j2 = second.argmax(1)
    h2 = second[inds, j2]

    # Check both the twelve-fold harmonic and whether a mark occurs in
    # most sectors. A single heavy stroke can carry harmonic energy.
    mark = f[:, 14:18].mean(1)
    freq = np.abs(np.fft.rfft(mark, axis=1))
    pitch = freq[:, 12] / np.maximum(np.linalg.norm(freq[:, 5:25], axis=1), 2)
    local = mark - 0.5 * (np.roll(mark, 4, axis=1) + np.roll(mark, -4, axis=1))
    groups = np.stack(
        [
            np.roll(local, k, axis=1).reshape(-1, 12, 8)[:, :, :4].max(-1)
            for k in range(0, 8, 2)
        ],
        1,
    )
    picked = groups[inds, groups.mean(2).argmax(1)]
    stable = np.percentile(picked, 20, axis=1)
    ink = np.sqrt(np.maximum(0, picked.mean(1)) * np.maximum(stable, 0))
    score = (
        ink
        / (5 + core)
        * np.clip(rim / 20, 0, 1)
        * np.clip(h / 27, 0, 1)
        * np.clip((h2 + 6) / 21, 0, 1)
        * np.clip(pivot / 22, 0, 1)
        * pitch
    )
    strong = (score >= 0.28) & (pitch >= 0.38) & ((core <= 20) | (h > 1.8 * core))
    # Weak strokes need especially regular marks. A high-contrast central
    # pattern also appears on round tables and textured plates.
    if not broad:
        strong &= score * np.sqrt(pitch) >= 0.24
    # A foreshortened second face loses its mark spacing at low resolution.
    # It still needs a clear rim, central pivot and two independent hands.
    paired = (
        (rim >= 25)
        & (pivot >= 25)
        & (h >= 22)
        & (h2 >= 16)
        & (h2 > 1.7 * core)
        & (ink >= 3)
    )
    return score, strong, paired, j, j2, h, h2, core, f


def _hand(f, direction, contrast):
    # Stop the pointer where it ceases to stand apart from both flanks.
    v = f[:, direction]
    side = 0.5 * (f[:, (direction + 5) % 96] + f[:, (direction - 5) % 96])
    tip = 10
    for k in range(10, 18):
        if v[k] - side[k] < max(6, 0.22 * contrast):
            break
        tip = k
    unit = _UNIT[direction]
    perp = np.array([-unit[1], unit[0]]) * 0.06
    end = unit * tip / 20
    return np.stack([-perp, end - perp, end + perp, perp])


def _neighbor(candidate, kept):
    x, y, _, height, _ = candidate
    for u, v, _, d, _ in kept:
        if (
            0.78 < height / d < 1.28
            and abs(y - v) < 0.22 * d
            and 0.6 * d < abs(x - u) < 1.8 * d
        ):
            return True
    return False


def propose(gray, *, broad=False):
    """Return measured rim, face and visible hands in the input coordinates."""
    cases = np.asarray(list(_rims(gray)))
    if not len(cases):
        return
    axes = _axes(cases)
    polar = _polar(gray, cases[:, :2], axes)
    score, strong, pair, j, j2, h, h2, core, f = _measure(polar, broad=broad)
    kept = []
    anchors = []
    order = np.argsort(-score)
    for i in np.r_[order[strong[order]], order[(~strong & pair)[order]]]:
        x, y, width, height, _ = cases[i]
        if not strong[i] and (width > 0.8 * height or not _neighbor(cases[i], anchors)):
            continue
        if any(np.hypot(x - u, y - v) < 0.5 * max(d, height) for u, v, _, d, _ in kept):
            continue
        kept.append(cases[i])
        if strong[i]:
            anchors.append(cases[i])

        def project(unit, i=i):
            return np.clip(cases[i, :2] + unit @ axes[i], 0, gray.shape[::-1])

        parts = [("clock", project(1.15 * _POLY)), ("clock_face", project(_POLY))]
        for direction, contrast in [(j[i], h[i]), (j2[i], h2[i])]:
            if contrast >= max(12, core[i] * 1.3):
                parts.append(
                    ("clock_hand", project(_hand(f[i], direction, contrast)), 1)
                )
        yield float(score[i]), parts
