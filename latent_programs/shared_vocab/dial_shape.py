"""Look for the synchronized rim, sparse center and repeated marks on a dial."""

import cv2 as cv
import numpy as np


def proposals(g):
    x = cv.GaussianBlur(g, (3, 3), 0.75)
    z = []
    for lo, hi, lim in [(9, 24, 19), (23, 53, 27), (48, 84, 37)]:
        a = cv.HoughCircles(
            x,
            cv.HOUGH_GRADIENT,
            1,
            lo,
            param1=72,
            param2=lim,
            minRadius=lo,
            maxRadius=hi,
        )
        if a is not None:
            z.extend(a[0, :6])
    return np.array(z)


def sample(g, c):
    angle = np.arange(144)[None, None, :] * 2 * np.pi / 144
    rad = np.arange(0, 1.17, 0.025)[None, :, None] * c[:, 2, None, None]
    x = rad * np.sin(angle) + c[:, 0, None, None] - 0.5
    y = -rad * np.cos(angle) + c[:, 1, None, None] - 0.5
    a = cv.remap(
        g,
        np.stack((x, y), 3).reshape(-1, 144, 2).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )
    return a.reshape(len(c), -1, 144).astype("f")


def detail(f):
    r = np.abs(f[:, 4:] - f[:, :-4])
    sync = np.maximum(
        np.quantile(r[:, 34:43], 0.25, axis=2).max(1),
        np.quantile(r[:, 32:40], 0.15, axis=2).max(1),
    )
    med = np.median(f[:, 8:22], axis=(1, 2))[:, None, None]
    # Test a set of possible dial radii, light and dark markings
    face = f - med
    polarity = np.where(np.median(face[:, 26:34], axis=(1, 2)) < 0, -1, 1)
    face *= polarity[:, None, None]
    center = face[:, 8:22].mean(1)
    high = center.max(1)
    core = np.median(abs(face[:, 8:22]), axis=(1, 2))
    allscore = []
    for start in [20, 23, 26, 29]:
        band = face[:, start : start + 6]
        z = band.mean(1)
        # separation between numerals
        z = z - np.roll(z, 6, axis=1) * 0.5 - np.roll(z, -6, axis=1) * 0.5
        values = np.stack(
            [
                np.roll(z, shift, axis=1).reshape(-1, 12, 12)[:, :, :5].max(2)
                for shift in [0, 2, 4, 6, 8, 10]
            ],
            1,
        )
        aligned = values.mean(2)
        ratio = aligned.max(1) / np.maximum(1, aligned.mean(1))
        best = values[np.arange(len(f)), np.argmax(aligned, axis=1)]
        ink = best.mean(1)
        q = np.percentile(best, 20, axis=1)
        s = (
            (ink.clip(min=0) ** 0.5)
            * (q.clip(min=0) ** 0.5)
            / (core + 8)
            * np.minimum(sync / 45, 1)
            * np.minimum(high / 45, 1)
            * ratio
        )
        allscore.append(np.stack([s, sync, ink, q, ratio, core, high], 1))
    data = np.stack(allscore, 1)
    return data[np.arange(len(f)), np.argmax(data[:, :, 0], axis=1)]


def propose(gray, *, broad=False):
    """Consider each circle once, even if several scales picked up its rim."""
    centers = proposals(gray)
    if not len(centers):
        return
    xy = centers[:, :2]
    margin = np.minimum(xy, gray.shape[::-1] - xy).min(axis=1)
    centers = centers[margin >= 0.7 * centers[:, 2]]
    if not len(centers):
        return
    polar = sample(gray, centers)
    scores, rim, _, _, _, spread, radial = detail(polar).T
    angles = np.arange(12) * np.pi / 6
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    taken = []
    for j in np.argsort(-scores):
        if scores[j] < 1.25:
            break
        # The rim must be supported at one radius across the dial. A hand
        # should stand out from the central field, unlike a textured plate.
        if not broad and (rim[j] < 27 or radial[j] < 5 * max(5, spread[j])):
            continue
        x, y, r = centers[j]
        if any(np.hypot(x - u, y - v) < max(r, w) for u, v, w in taken):
            continue
        taken.append((x, y, r))
        outline = np.clip([x, y] + r * unit, 0, gray.shape[::-1])
        yield float(scores[j]), [("clock", outline)]
