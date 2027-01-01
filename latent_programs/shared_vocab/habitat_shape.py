"""Measure playing surfaces and rows of wall fixtures behind existing objects.

Fit the boundaries in a small unpadded frame. A hue transition needs
support along an extended seam and an independent crossing or return.
The lighting rule uses only luminance and geometry.
"""

from itertools import combinations

import cv2 as cv
import numpy as np


def responses(gray, image):
    # Opponent differences separate candidate materials under common shading.
    h, w = gray.shape
    rgb = cv.resize(image, (w, h), interpolation=cv.INTER_AREA).astype("f")
    rgb = cv.GaussianBlur(rgb, (3, 3), 0.72)
    r, g, b = rgb.transpose(2, 0, 1)
    grass = (g - r > 5) & (g - b > 15)
    dirt = (r - g > 11) & (r - b > 22) & (g >= b)
    if min(dirt.mean(1).max(), grass.mean(1).max()) < 0.4:
        return
    return grass, dirt


def junctions(a, b):
    # Fit transverse contacts by voting on slope and intercept. Require
    # independent columns on both sides of the frame to support the line.
    h, w = a.shape
    ac = cv.blur(a.astype("f"), (3, 7))
    bc = cv.blur(b.astype("f"), (3, 7))
    v = np.minimum(ac[:-8], bc[8:])
    y, x = np.where(v > 0.59)
    if len(x) < 0.25 * w:
        return
    m = np.arange(-0.25, 0.251, 0.025)[:, None]
    c = (y + 4.5) - m * (x + 0.5 - w / 2)
    index = np.rint(c).astype(int).clip(0, h - 1)
    hist = np.bincount(
        (index + np.arange(len(m))[:, None] * h).ravel(),
        weights=np.broadcast_to(v[y, x], index.shape).ravel(),
        minlength=h * len(m),
    ).reshape(-1, h)
    score = cv.blur(hist, (5, 1)) / w
    peaks = (score == cv.dilate(score, np.ones((5, 11)))) & (score > 0.22)
    yy, xx = np.where(peaks)
    for j in np.argsort(-score[yy, xx]):
        slope = m[yy[j], 0]
        base = xx[j]
        cols = np.unique(x[abs(c[yy[j]] - base) < 3])
        if len(cols) < w * 0.37 or cols[0] > w * 0.22 or cols[-1] < w * 0.78:
            continue
        yield float(score[yy[j], xx[j]]), float(slope), int(base), cols


def band(a, m, c, sign):
    h, w = a.shape
    x = np.arange(w)
    y = c + m * (x + 0.5 - w / 2)
    d = np.arange(h)
    yy = np.floor(y + sign * (d[:, None] + 0.5)).astype(int)
    profile = (a[yy.clip(0, h - 1), x] & (yy >= 0) & (yy < h)).mean(1)
    offset = next((i for i in range(5, h) if profile[i] < 0.32), h)
    return offset


def passage(g, d, m, c):
    h, w = g.shape
    x = np.arange(w)
    y = (
        np.floor(c + (x + 0.5 - w / 2) * m + np.arange(-9, 9)[:, None])
        .astype(int)
        .clip(0, h - 1)
    )
    blocked = (g | d)[y, x].mean(0) < 0.4
    diff = np.diff(np.r_[0, blocked.astype(int), 0])
    for a, b in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1), strict=True):
        if min(a, w - b) > 4 and 0.02 * w < b - a < 0.39 * w:
            return True
    return False


def texture(gray, g, d, m, c, top, bottom):
    h, w = g.shape
    x = np.arange(w)
    y = np.floor(
        c + (x + 0.5 - w / 2) * m + np.arange(-top + 2, bottom - 2)[:, None]
    ).astype(int)
    # Fine-scale texture inside both material zones.
    res = cv.absdiff(gray, cv.GaussianBlur(gray, (5, 5), 1.2))
    z = res[y.clip(0, h - 1), x]
    interior = (y > 0) & (y < h - 1)
    a = g[y.clip(0, h - 1), x] & interior
    b = d[y.clip(0, h - 1), x] & interior
    if not a.any() or not b.any():
        return 0
    return min(float(z[a].mean()), float(z[b].mean()))


FIELD = "extended turf and earth seam with a crossing or return"
LAMPS = "aligned downlights on a bounded wall"
FORMS = {
    "outfield_grass": "green",
    "infield_dirt": "hide",
    "dirt_track": "clay",
    "wall": "plaster",
    "wall_light": "frame",
}


def polygon(w, h, upper, lower):
    u = np.array([0, w])
    a, b = [m * (u - w / 2) + c for m, c in (upper, lower)]
    return np.c_[np.r_[u, u[::-1]], np.r_[a, b[::-1]].clip(0, h)] / [w, h]


def field(gray, image):
    z = responses(gray, image)
    if z is None:
        return []
    g, d = z
    h, w = g.shape
    for score, m, c, cols in junctions(g, d):
        top = band(g, m, c, -1)
        bottom = band(d, m, c, 1)
        if min(top, bottom) < 10 or c < 0.21 * h or score < 0.34:
            continue
        crossing = passage(g, d, m, c)
        opposite = [
            (s, sl, b)
            for s, sl, b, _ in junctions(d, g)
            if s > 0.32 and abs(sl - m) < 0.15
        ]
        far = next(((sl, b) for _, sl, b in opposite if abs(c - top - b) < 6), None)
        near = next(((sl, b) for _, sl, b in opposite if abs(c + bottom - b) < 6), None)
        if not crossing and not (far or near):
            continue
        if texture(gray, g, d, m, c, top, bottom) < 1.1:
            continue
        farline = far or (m, c - top)
        nearline = near or (m, c + bottom)
        if min((c - farline[1]) + (m - farline[0]) * np.array([-w / 2, w / 2])) < 2:
            continue
        if min((nearline[1] - c) + (nearline[0] - m) * np.array([-w / 2, w / 2])) < 2:
            continue
        parts = [
            ("outfield_grass", polygon(w, h, farline, (m, c))),
            ("infield_dirt", polygon(w, h, (m, c), nearline)),
        ]
        # A narrow path on the far side can be measured independently.
        if far:
            sl, b = far
            depth = band(d, sl, b, -1)
            if 5 < depth < 0.55 * top and b > depth + 3:
                parts.insert(0, ("dirt_track", polygon(w, h, (sl, b - depth), far)))
        details = {
            "method": "RGB rules",
            "support_columns": len(cols),
            "interrupted": crossing,
            "other_contact": bool(far or near),
        }
        return [(score, parts, FIELD, details)]
    return []


def find(gray):
    h, w = gray.shape
    z = gray[: int(h * 0.48)].astype("f")
    if len(z) < 16 or w < 32:
        return []
    mark = cv.blur(z, (3, 3))
    halo = cv.blur(z, (5, 5))
    a = mark[6:-7, 6:-6]
    sides = np.minimum(mark[6:-7, :-12], mark[6:-7, 12:])
    low = halo[13:, 6:-6]
    shoulder = np.maximum(halo[5:-8, :-12], halo[5:-8, 12:])
    score = np.minimum((sides - a), 0.5 * (low - shoulder))
    score = np.minimum(score, (low - a) * 0.35)
    xs, ys = np.where(
        (
            (score > 22)
            & (score == cv.dilate(score, np.ones((7, 9), "u1")))
            & (low > 140)
        ).T
    )
    res = []
    for x, y in zip(xs, ys):
        q = x + 6
        r = y + 6
        patch = z[r - 6 : r, q - 5 : q + 6]
        ridge = patch[:, [0, 10]].mean(1) - patch[:, 4:7].min(1)
        upper = patch[:, [0, 10]]
        if (ridge > 10).sum() < 4:
            continue
        res.append(
            (int(q), int(r), int(score[y, x]), int(low[y, x]), int(upper.std(0).mean()))
        )
    return res


def align(pts):
    # A flat response has several equally strong pixels. Keep only one
    # fixture at each mount before checking whether three mounts line up.
    candidates = []
    for p in pts:
        if p[3] <= 187 or p[4] >= 20:
            continue
        if any(abs(p[0] - q[0]) <= 4 and abs(p[1] - q[1]) <= 3 for q in candidates):
            continue
        candidates.append(p)
    for a, b, c in combinations(candidates, 3):
        dx = c[0] - a[0]
        if min(b[0] - a[0], c[0] - b[0]) < max(15, 0.24 * dx):
            continue
        slope = (c[1] - a[1]) / dx
        if abs(slope) > 0.15:
            continue
        row = [p for p in candidates if abs(p[1] - a[1] - slope * (p[0] - a[0])) < 3.1]
        if b in row:
            return row


def edges(gray, row):
    x, y, *_ = np.array(row).T
    m, b = np.polyfit(x, y, 1)
    x0 = max(0, x[0] - round(0.8 * (x[1] - x[0])))
    x1 = min(gray.shape[1], x[-1] + round(0.8 * (x[-1] - x[-2])))
    u = np.arange(x0, x1)
    step = np.arange(-20, 25)
    field = gray[
        (np.rint(m * u + b).astype(int) + step[:, None]).clip(0, len(gray) - 1), u
    ].astype(float)
    v = field[2:] - field[:-2]
    base = step[1:-1]
    top = np.where(base < -4, (v > 22).mean(1), 0)
    bottom = np.where(base > 8, (v < -22).mean(1), 0)
    i = top.argmax()
    j = bottom.argmax()
    return (
        float(top[i]),
        float(bottom[j]),
        float(m),
        float(b),
        int(base[i]),
        int(base[j]),
        int(x0),
        int(x1),
    )


def lighting(gray):
    h, w = gray.shape
    row = align(find(gray))
    if not row:
        return []
    # Reject keyboard seams, signs and windows. The space beneath each
    # housing must brighten relative to the wall on both sides of its stem.
    gain = [
        low - float(gray[y - 5 : y - 1, x - 5 : x + 6 : 10].mean())
        for x, y, _, low, _ in row
    ]
    if min(gain) < 35 or np.mean(gain) < 50:
        return []
    # A sill or snow bank also brightens under several uprights. Check
    # that the bright band has a separate lobe under each mount.
    lobes = []
    for x, y, *_ in row:
        if x < 7 or x + 7 >= w:
            continue
        patch = gray[y + 5 : y + 8]
        center = patch[:, x - 2 : x + 3].mean()
        sides = (
            patch[:, x - 9 if x >= 9 else 0 : x - 6].mean()
            + patch[:, x + 7 : x + 10].mean()
        ) / 2
        lobes.append(center - sides)
    if len(lobes) < 3 or np.median(lobes) < 30:
        return []
    up, down, m, b, t, k, l, r = edges(gray, row)
    if down < 0.6:
        return []
    parts = []
    if up > 0.25:
        x = np.array([l, r, r, l])
        y = (m * x + b + [t, t, k, k]).clip(0, h)
        parts.append(("wall", np.c_[x, y] / [w, h]))
    for x, y, _, low, _ in row:
        patch = gray[y - 3 : y + 7, x - 2 : x + 3]
        clear = np.flatnonzero(np.median(patch[4:], axis=1) > 0.88 * low)
        end = y + 1 + (int(clear[0]) if len(clear) else 4)
        # The bright transition measures the lip. The stem must reach at
        # least the six-row span verified by the ridge test.
        top = min(y - 3, end - 6)
        poly = np.array([[x - 2, top], [x + 3, top], [x + 3, end], [x - 2, end]])
        parts.append(("wall_light", poly / [w, h]))
    return [
        (
            down,
            parts,
            LAMPS,
            {"method": "grayscale rules", "aligned_fixtures": len(row)},
        )
    ]


def detect(gray, image=None):
    if min(gray.shape) < 32:
        return []
    return lighting(gray) + (field(gray, image) if image is not None else [])


def insert(rows, size, found, *, trace=False):
    from .object_shapes import reindex

    if not found:
        return rows
    roles = {p.get("role") for p, _, _ in rows}
    result = rows.copy()
    for score, parts, rule, details in found:
        new = [(name, q) for name, q in parts if name not in roles]
        if len(result) + len(new) > 96:
            continue
        for role, q in new:
            info = (
                {
                    "rule": rule,
                    "fit": round(float(score), 5),
                    "uncertain": True,
                    "inferred_role": role,
                    **details,
                }
                if trace
                else rule
            )
            result.append(({"role": role, "form": FORMS[role]}, q * size, info))
            roles.add(role)
    if len(result) == len(rows):
        return rows
    # The original generic ground remains below its more specific bands.
    slot = next(
        (
            i
            for i, (a, _, _) in enumerate(rows)
            if a.get("role") not in ("sky", "ground", "ceiling")
        ),
        len(rows),
    )
    return reindex(
        result, [*range(slot), *range(len(rows), len(result)), *range(slot, len(rows))]
    )
