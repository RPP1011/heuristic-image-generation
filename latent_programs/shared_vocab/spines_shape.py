"""Resolve tightly spaced upright volumes on a shared horizontal support.

The search uses the thumbnail grid from spine_shape. No color is tied to
a category. Independent differences across seams help disambiguate a row
of differently bound volumes from a single textured or slatted surface.
"""

import itertools

import cv2 as cv
import numpy as np

from .spine_shape import _regions


def _rows(gray, rgb):
    for s, x, y, h in _regions(gray.astype("f")):
        if s < 12 or (h < 12 and y > 1.4 * h):
            continue
        x, y, h = map(int, (x, y, h))
        a = max(0, x - 14)
        b = min(x + 14, gray.shape[1])
        base = max(y - h + 1, 0)
        w = rgb[base : y + 1, a:b].astype(float)
        p = w.mean(0)
        c = p - p.mean(1, keepdims=True)
        m = np.abs(np.diff(c, axis=0))
        ch = m.mean()
        pc = np.linalg.svd(c - c.mean(0), compute_uv=False)[:2] / np.sqrt(len(c))
        # Require variation in two independent chromatic directions.
        if ch <= 5 or pc[1] <= max(4, 0.22 * pc[0]):
            continue
        u = np.diff(w, axis=1)
        v = np.diff(w, axis=0)
        # A boundary must recur with the same direction of contrast along
        # its height. Collapse adjacent responses to the same step.
        diff = p[1:] - p[:-1]
        amp = np.linalg.norm(diff, axis=1)
        resp = (u * diff).sum(2) / (amp + 0.01)
        persistent = (resp > 10).mean(0)
        rise = (diff[1:] * diff[:-1]).sum(1) <= 0
        q = (amp > 20) & (persistent > 0.56)
        q[1:] &= rise | (amp[1:] >= amp[:-1])
        q[:-1] &= rise | (amp[:-1] > amp[1:])
        peaks = np.where(q)[0]
        if len(peaks) < 9:
            continue
        cuts = np.diff(peaks)
        ok = (cuts > 1) & (cuts < 0.54 * h + 1)
        power = np.mean(amp) / np.mean(np.linalg.norm(u, axis=2))
        coherence = ch / (np.mean(abs(u - u.mean(2, keepdims=True))) + 0.5)
        grain = np.mean(abs(v))
        ratio = np.mean(abs(diff)) / (grain + 0.5)
        # Repeating stripes and smooth slats lack the irregular spacing
        # and moderate within-strip variation of bindings.
        periodic = max(
            np.sum(diff[i:] * diff[:-i]) / (np.sum(diff**2) + 0.1) for i in range(2, 9)
        )
        if (
            ok.sum() >= 6
            and power > 0.75
            and coherence > 0.73
            and 1.75 < ratio < 3
            and periodic < 0.2
            and np.mean(persistent[peaks]) >= 5 / 6
        ):
            yield s, y, h, a, b, peaks, persistent


def _base_supported(strip, bottom, peaks):
    """A cropped row needs a visible endpoint where the seams meet the shelf."""
    if not 0 < bottom < len(strip):
        return False
    sides = strip[bottom - 1 : bottom + 1].astype(float)
    across = np.abs(np.diff(sides, axis=1))[:, peaks].mean((1, 2))
    return across[1] < 0.5 * across[0]


def detect(gray, image=None):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or min(gray.shape) < 12:
        return []
    if image.shape[:2] != gray.shape:
        image = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    found = []
    for s, y, h, a, b, peaks, persistent in _rows(gray, image):
        # Snap row endpoints to the local top and base transitions,
        # allowing a row to run off the top of the frame.
        edge = np.abs(np.diff(image[:, a:b].astype(float), axis=0)).mean((1, 2))
        bottom = y + np.argmax(edge[y - 1 : y + 3])
        top = 0 if y <= 1.4 * h else y - h - 3 + np.argmax(edge[y - h - 4 : y - h + 4])
        if top == 0 and not _base_supported(image[:, a:b], bottom, peaks):
            continue
        for left_peak, right_peak in itertools.pairwise(peaks):
            if not max(2, h / 10) <= right_peak - left_peak <= h * 0.4:
                continue
            if persistent[left_peak] + persistent[right_peak] < 1.5:
                continue
            if min(persistent[left_peak], persistent[right_peak]) < 0.6:
                continue
            left = a + 1 + left_peak
            # Half-pixel inset at a weak boundary protects neighboring pieces.
            right = a + 1 + right_peak - (0.5 if persistent[right_peak] < 0.7 else 0)
            q = (
                np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
                / gray.shape[::-1]
            )
            found.append(
                (
                    float(s),
                    [("book", q)],
                    "persistent adjacent seams on an irregular shelf row",
                    {
                        "seams": len(peaks),
                        "boundary_support": float(
                            min(persistent[left_peak], persistent[right_peak])
                        ),
                    },
                )
            )
    return found
