"""Label-independent regions and reusable structural measurements on a gray image."""

import cv2 as cv
import numpy as np


def boxes(gray):
    """Propose closed edges, interrupted edges, upright pairs and horizontal fields."""
    h, w = gray.shape
    if min(h, w) < 5:
        return np.empty((0, 4), int)
    smooth = cv.GaussianBlur(gray, (3, 3), 0.7)
    lines = cv.Canny(smooth, 35, 90)
    items = {}
    for kernel in (None, (3, 3), (7, 3)):
        a = (
            lines
            if kernel is None
            else cv.morphologyEx(lines, cv.MORPH_CLOSE, np.ones(kernel, np.uint8))
        )
        for contour in cv.findContours(a, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, dx, dy = cv.boundingRect(contour)
            if min(dx, dy) >= 4 and dx * dy >= 24:
                items[x, y, x + dx, y + dy] = None
    # A compact contour can mark the start of a larger vertical column.
    for x, y, r, b in list(items):
        d = (r - x + b - y) / 2
        if 4 <= d <= h / 5 and 0.58 <= (r - x) / (b - y) <= 1.65:
            mid = (x + r) / 2
            items[
                max(0, round(mid - 1.25 * d)),
                y,
                min(w, round(mid + 1.25 * d)),
                min(h, round(y + 6.7 * d)),
            ] = None
    edge = np.abs(np.diff(smooth.astype(float), axis=0)).mean(1)
    for y in np.arange(1, 5) * h // 5:
        radius = max(1, h // 10)
        start = max(1, y - radius)
        t = start + edge[start - 1 : min(h - 1, y + radius)].argmax()
        for k in (y, t):
            if min(k, h - k) >= 3:
                items[0, 0, w, k] = items[0, k, w, h] = None
    return np.asarray(list(items), int).reshape(-1, 4)


def measurements(gray, rects):
    """Box coordinates are left, top, exclusive right, exclusive bottom."""
    h, w = gray.shape
    q = np.asarray(rects, int).reshape(-1, 4)
    x, y, r, b = q.T
    if (
        (x < 0).any()
        or (y < 0).any()
        or (r > w).any()
        or (b > h).any()
        or (x >= r).any()
        or (y >= b).any()
    ):
        raise ValueError("Expected nonempty regions inside the image")
    dx, dy = r - x, b - y
    mx, my = (x + r) // 2, (y + b) // 2
    sx, sy = np.maximum(1, dx // 5), np.maximum(1, dy // 5)

    def average(table, x1, y1, x2, y2):
        return (
            table[y2, x2] + table[y1, x1] - table[y1, x2] - table[y2, x1]
        ) / np.maximum(1, (x2 - x1) * (y2 - y1))

    f = {
        "width": dx / w,
        "height": dy / h,
        "aspect": dx / dy,
        "top": y / h,
        "bottom": b / h,
        "side_margin": np.minimum(x, w - r) / w,
    }
    g = gray.astype("f")
    gx = cv.Sobel(g, cv.CV_32F, 1, 0) / 8
    gy = cv.Sobel(g, cv.CV_32F, 0, 1) / 8
    mag = cv.magnitude(gx, gy)

    def integral(a):
        return cv.integral(a, sdepth=cv.CV_64F)

    horizontal = integral(abs(gy))
    vertical = integral(abs(gx))
    energy = integral(mag)
    for name, field in [("across", vertical), ("down", horizontal), ("edges", energy)]:
        f[name] = average(field, x, y, r, b)
        f[name + "_top"] = average(field, x, y, r, y + sy)
        f[name + "_base"] = average(field, x, b - sy, r, b)
        f[name + "_sides"] = (
            average(field, x, y, x + sx, b) + average(field, r - sx, y, r, b)
        ) * 0.5
        f[name + "_flank_difference"] = abs(
            average(field, x, y, mx, b) - average(field, mx, y, r, b)
        )
        f[name + "_vertical_difference"] = average(field, x, y, r, my) - average(
            field, x, my, r, b
        )
    left = average(vertical, np.maximum(0, x - 1), y, x + 1, b)
    right = average(vertical, r - 1, y, np.minimum(w, r + 1), b)
    top = average(horizontal, x, np.maximum(0, y - 1), r, y + 1)
    base = average(horizontal, x, b - 1, r, np.minimum(h, b + 1))
    f.update(
        uprights=np.minimum(left, right),
        rails=np.minimum(top, base),
        closure=np.minimum.reduce([left, right, top, base]),
        rail_balance=abs(top - base),
        side_balance=abs(left - right),
        direction=(f["across"] - f["down"]) / (f["edges"] + 1),
    )
    center = average(energy, x + sx, y + sy, r - sx, b - sy)
    f["rim_strength"] = f["edges"] - center
    f["core"] = center
    f["above"] = average(energy, x, np.maximum(y - 2 * sy, 0), r, y)
    f["below"] = average(energy, x, b, r, np.minimum(h, b + 2 * sy))
    f["surround"] = (
        average(
            energy,
            np.maximum(x - sx, 0),
            np.maximum(y - sy, 0),
            np.minimum(r + sx, w),
            np.minimum(b + sy, h),
        )
        - f["edges"]
    )
    # Opposite slopes after reflection support a symmetric outline.
    xs = np.minimum(
        r[:, None] - 1, x[:, None] + dx[:, None] * np.arange(1, 16, 2) // 16
    )
    ys = np.minimum(
        b[:, None] - 1, y[:, None] + dy[:, None] * np.arange(1, 16, 2) // 16
    )
    sampled = g[ys[:, :, None], xs[:, None, :]]
    diff = abs(sampled - sampled[:, :, ::-1])
    f["mirror_error"] = diff.mean((1, 2))
    f["upper_mirror_error"] = diff[:, :3].mean((1, 2))
    f["lower_mirror_error"] = diff[:, 5:].mean((1, 2))
    f["variation"] = sampled.std((1, 2))
    f["mirror_ratio"] = f["mirror_error"] / (f["variation"] + 1)
    for axis, name in [(1, "horizontal"), (2, "vertical")]:
        a = np.diff(sampled, axis=axis)
        f[name + "_turns"] = (
            (a.take(range(6), axis=axis) * a.take(range(1, 7), axis=axis)) < -100
        ).mean((1, 2))
        f[name + "_coherence"] = abs(a.mean(3 - axis)).mean(1)
    return {name: np.asarray(v, dtype=np.float32) for name, v in f.items()}


def proposals(gray):
    rects = boxes(gray)
    return rects, measurements(gray, rects)
