"""Scan a shared orientation field without supplying the size or location of the subject."""

import cv2
import numpy as np

from .profile_shape import field

scales = (12.0, 15.5, 20.0, 26.0, 33.0, 42.0, 54.0, 69.0, 89.0, 115.0, 148.0)
config = {"car": (7, 9, 8, 1.5), "person": (13, 7, 10, 1.5)}


def scan(g, weights, limit=5, minimum=0, patch=True):
    out = {k: [] for k in weights}
    for width in scales:
        scale = 16 / width
        if width > max(g.shape) * 1.13:
            break
        sized = cv2.resize(
            g,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA,
        )
        cells = field(sized)
        for role, t in weights.items():
            h, w, k, b = config[role]
            size = width * k / 8
            margin = w // 2
            a = np.pad(cells, ((0, 2), (margin, margin), (0, 0)))
            if a.shape[0] < h:
                continue
            s = cv2.matchTemplate(a, t, cv2.TM_CCORR)
            keep = (s == cv2.dilate(s, np.ones((5, 5), "u1"))) & (s >= minimum)
            yy, xx = np.where(keep)
            if not len(xx):
                continue
            scores = s[yy, xx]
            for j in np.argsort(-scores)[:limit]:
                u, v = xx[j], yy[j]
                x = (u + 0.25) * width / 8 - 0.5
                y = (v + h - b + 0.25) * width / 8 - 0.5
                if (
                    x < 0.10 * size
                    or x > g.shape[1] - 0.10 * size
                    or y > len(g) + 0.03 * size
                ):
                    continue
                out[role].append(
                    (
                        float(scores[j]),
                        float(x),
                        float(y),
                        float(size),
                        a[v : v + h, u : u + w].copy() if patch else None,
                    )
                )
    for role, items in out.items():
        filtered = []
        for it in sorted(items, key=lambda m: -m[0]):
            v, x, y, size, _ = it
            if not any(
                abs(x - u) < (0.45 if role == "car" else 0.20) * max(size, r)
                and abs(y - t) < 0.28 * max(size, r)
                for _, u, t, r, _ in filtered
            ):
                filtered.append(it)
            if len(filtered) >= limit:
                break
        out[role] = filtered
    return out
