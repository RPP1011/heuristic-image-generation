"""Measure a central support and wider base below an independently found case."""

import cv2
import numpy as np


def support(gray, case):
    c, d = case[2:] - 0.5
    u = c - d
    normal = np.array([-u[1], u[0]])
    y, x = np.mgrid[0:36, -34:35] / 100
    pts = 0.5 * (c + d) + x[..., None] * u + y[..., None] * normal
    a = cv2.remap(
        gray, pts.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype("f")
    # Search different spans and small lateral offsets. The post must stand
    # out from both sides at once, in either polarity.
    left, right = np.mgrid[18:40, 30:52].reshape(2, -1)
    ok = (right - left >= 6) & (right - left <= 22) & (abs(right + left - 68) <= 18)
    left, right = left[ok], right[ok]
    summed = np.pad(np.cumsum(a, axis=1), ((0, 0), (1, 0)))

    def average(a, b):
        return (summed[:, b] - summed[:, a]) / (b - a)

    mid = average(left + 1, right - 1)
    l = mid - average(left - 7, left - 1)
    r = mid - average(right + 1, right + 7)
    contrast = np.minimum(abs(l), abs(r)) * (l * r > 0)
    good = contrast[2:14].clip(0, 52)
    strength = (
        good.mean(0) - 0.6 * abs(left + right - 68) - 0.36 * abs(right - left - 14)
    )
    k = strength.argmax()
    if strength[k] < 16 or (good[:, k] > 14).sum() < 7:
        return
    u, v = left[k], right[k]
    center = round((u + v) * 0.5)
    # Require a transverse step extending to both sides, close to where
    # the upright ends. Reject a stripe continuing down the photograph.
    region = a[:, center - 23 : center + 24]
    delta = region[5:] - region[:-5]
    profile = np.abs(delta[:, 4:43].mean(1))
    idx = profile[8:25].argmax() + 8
    start = idx + 2
    left_step = delta[idx, 4:15].mean()
    right_step = delta[idx, 32:43].mean()
    if (
        profile[idx] < 16
        or min(abs(left_step), abs(right_step)) < 11
        or left_step * right_step < 0
        or contrast[start - 6 : start, k].mean() < 14
        or contrast[start + 2 : start + 6, k].mean() > 0.75 * strength[k]
    ):
        return
    # A shelf would continue past both ends of the apparent foot.
    step = (a[idx + 5] - a[idx]) * np.sign(left_step)
    if max(step[:6].mean(), step[-6:].mean()) > 0.6 * profile[idx]:
        return
    edges = np.where(step > profile[idx] * 0.30)[0]
    if not len(edges):
        return
    lo = max(center - 30, int(edges[0]) - 2, 0)
    hi = min(center + 30, int(edges[-1]) + 2, len(step) - 1)
    if lo >= u - 2 or hi <= v + 2:
        return
    outline = [
        (0, u),
        (0, v),
        (start, v),
        (start + 3, hi),
        (start + 6, hi),
        (start + 6, lo),
        (start + 3, lo),
        (start, u),
    ]
    poly = np.array([pts[y, x] + 0.5 for y, x in outline])
    if (poly < 0).any() or (poly > gray.shape[::-1]).any():
        return
    return poly
