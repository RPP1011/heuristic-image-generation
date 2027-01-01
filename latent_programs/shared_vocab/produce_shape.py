"""Find clusters of similarly sized round fruit in a grayscale frame.

Each fruit has its own editable silhouette. Voting for coincident inward
normals gives candidate centers. Local tests measure boundary closure and
agreement with a smooth convex dome. Require independent contacts before
naming these ambiguous shapes. No single disc is sufficient.
"""

import cv2 as cv
import numpy as np


def peaks(g):
    """Accumulate votes along the strong local normals at each scale."""
    s = cv.GaussianBlur(g, (3, 3), 0.72)
    x = cv.Sobel(s, cv.CV_32F, 1, 0)
    y = cv.Sobel(s, cv.CV_32F, 0, 1)
    mag = cv.magnitude(x, y)
    v, u = np.where((mag > 38) & (cv.dilate(mag, None) * 0.72 < mag))
    norm = mag[v, u]
    dx = x[v, u] / norm
    dy = y[v, u] / norm
    h, w = g.shape
    rows = []
    for r in [4.5, 6.0, 8.0, 10.5, 14, 18.5, 24.5, 32]:
        # count support for centered radial edges
        ix = np.rint(u + r * dx).astype("i4").clip(0, w - 1)
        iy = np.rint(v + r * dy).astype("i4").clip(0, h - 1)
        a = np.bincount(iy * w + ix, minlength=h * w).astype("f").reshape(h, w)
        b = max(2, int(r * 0.22))
        hit = cv.boxFilter(a, -1, (2 * b + 1, 2 * b + 1), normalize=False)
        hit[: int(r * 0.75)] = 0
        hit[-int(r * 0.75) :] = 0
        hit[:, : int(r * 0.75)] = 0
        hit[:, -int(r * 0.75) :] = 0
        hit = cv.GaussianBlur(hit, (3, 3), 0.9)
        j, i = np.where(
            (cv.dilate(hit, np.ones((7, 7), "u1")) == hit) & (hit > 6.4 * r)
        )
        if len(i):
            rows.append(np.stack([i, j, np.full_like(i, r), hit[j, i] / r], 1))
    if not rows:
        return np.empty((0, 4))
    rows = np.vstack(rows)
    return rows[np.argsort(-rows[:, 3])[:55]]


def proposals(g):
    """Look for additional centers near partial or shared edges."""
    f = g.astype("f")
    rows = []
    for r in [4.0, 5.5, 7.0, 9.0, 12.0, 16.0, 21.0, 27.0]:
        sharp = cv.GaussianBlur(f, (0, 0), r * 0.21)
        broad = cv.GaussianBlur(f, (0, 0), r * 0.68)
        response = sharp - broad
        cutoff = max(3, round(0.66 * r))
        response[:cutoff] = 0
        response[-cutoff:] = 0
        response[:, :cutoff] = 0
        response[:, -cutoff:] = 0
        response = cv.GaussianBlur(response, (3, 3), 0.6)
        inside = response > 6
        if not inside.any():
            continue

        y, x = np.where(
            inside
            & (
                response
                == cv.dilate(response, np.ones((2 * int(r * 0.65) + 1,) * 2, "u1"))
            )
        )
        if not len(x):
            continue
        rows.append(np.stack([x, y, np.full_like(x, r), response[y, x] * 0.05 + 7], 1))
    if not rows:
        return np.empty((0, 4))
    return np.vstack(rows)


t = np.arange(24) * np.pi / 12
u = np.stack([np.cos(t), np.sin(t)], -1).astype("f")
levels = np.linspace(0.0, 1.60, 17)[:, None, None].astype("f") * u


def attrs(g, rows):
    """Fit an interior dome and compare contrast around an annulus."""
    if len(rows) < 3:
        return
    # radial samples; score several sizes
    x, y, r = rows.T[:3]
    coords = (rows[:, None, None, :2] + r[:, None, None, None] * levels).astype("f")
    v = (
        cv.remap(
            g,
            coords.reshape(len(rows), -1, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(-1, len(levels), len(t))
        .astype("f")
    )
    best = []
    for i in range(8, 14):
        inside = v[:, 2 : i - 1 : 2]
        corner = v[:, i - 2 : i].mean(1)
        outer = v[:, i + 1 : i + 3].mean(1)
        center = inside[:, :2].mean((1, 2))
        avg = inside.mean((1, 2))
        contrast = corner - outer
        high = np.minimum(1, abs(contrast) / 40).mean(1)
        low = np.clip(contrast / 40, -1, 1).mean(1)
        lift = center - corner.mean(1)
        # smooth sphere fit on interior by linear regression
        p0 = levels[2 : i - 1 : 2].reshape(-1, 2) / (i * 0.10)
        Z = np.stack(
            [np.ones(len(p0)), p0[:, 0], p0[:, 1], np.sqrt(1 - (p0 * p0).sum(1))], 1
        ).astype("f")
        flat = inside.reshape(len(v), -1)
        coeff = flat @ np.linalg.pinv(Z).T
        resid = abs(flat - coeff @ Z.T).mean(1)
        dx, dy = coeff[:, 1:3].T
        mag = np.hypot(dx, dy)
        radial = coeff[:, 3]
        speck = abs(v[:, 2 : i - 1] - np.roll(v[:, 2 : i - 1], 1, axis=-1)).mean((1, 2))

        # magnitude of contrast around middle frequencies
        tangent = abs(corner - np.roll(corner, 1, axis=-1)).mean(1)
        sd = inside.std((1, 2))

        # score emphasizes closed boundary, dome vs smooth disk
        score = (
            high
            + 0.4 * low
            + 0.46 * np.clip(lift / 50, 0, 1)
            + 0.38 * np.clip(radial / 70, 0, 1)
        ) / (5 + resid + 0.32 * speck + 0.12 * tangent)
        score *= np.minimum(1, (sd + 3) / 11)
        score *= 1 - 0.035 * abs(i - 10)
        best.append(
            np.stack(
                [
                    x,
                    y,
                    r * i * 0.10,
                    score,
                    lift,
                    resid,
                    mag,
                    tangent,
                    high,
                    low,
                    dx,
                    dy,
                    avg,
                ],
                -1,
            )
        )
    a = np.stack(best, 1)
    return a[np.arange(len(v)), np.argmax(a[:, :, 3], 1)]


def supported(a, min_radius):
    """Measure edge support, relative height and departure from the fit."""
    radius, score, lift, resid, high, low = a.T[[2, 3, 4, 5, 8, 9]]
    return a[
        (radius >= min_radius)
        & (score > 0.060)
        & (lift > 9)
        & (resid < 12)
        & (high > 0.40)
        & (low > 0.19)
    ]


def neighbors(x, y, r):
    dist = np.hypot(x - x[:, None], y - y[:, None]) / (r + r[:, None])
    ratio = np.minimum(r / r[:, None], r[:, None] / r)
    return dist, ratio


def graph(a):
    """Find triangular packs and hub fruits with three distinct neighbors."""
    a = supported(a, 5)
    if len(a) < 3:
        return []
    x, y, r, score, mag, high, dx, dy, avg = a.T[[0, 1, 2, 3, 6, 8, 10, 11, 12]]
    dist, ratio = neighbors(x, y, r)
    close = (dist > 0.72) & (dist < 1.42) & (ratio > 0.70)
    light = np.exp(-np.hypot(dx - dx[:, None], dy - dy[:, None]) / 28) * np.exp(
        -np.abs(avg - avg[:, None]) / 40
    )
    pri = light * (np.abs(dist - 1.06) < 0.23) * close
    weights = score * np.sqrt(r) * (1 + 0.6 * high + 0.52 * np.clip(mag / 40, 0, 1))
    support = np.sum(pri * weights, axis=1)
    keep = []
    for j in np.argsort(-weights * (1 + 0.5 * np.clip(support, 0, 2.5))):
        if any(dist[j, i] < 0.74 for i in keep):
            continue
        keep.append(j)
    g = close[keep][:, keep]
    k = np.flatnonzero((g @ g.T & g).any(1) | (g.sum(1) >= 3))
    if len(k) < 3:
        return []
    cluster = g[k].any(0)
    return a[keep][cluster]


def cluster(g, a):
    """Require several independent contacts with comparable size and exposure."""
    if len(a) < 4:
        return
    x, y, r, tangent, avg = a.T[[0, 1, 2, 7, 12]]
    dist, ratio = neighbors(x, y, r)
    same = np.abs(avg - avg[:, None])
    support = (dist > 0.72) & (dist < 1.48) & (ratio > 0.71) & (same < 38)
    if support.sum() < 8 or avg.std() > 25 or tangent.mean() > 9.5:
        return
    # A manufactured grid or pile of small berries has close, uniform spacing.
    # Compare scale variation with the frequency of contacts.
    degree = support.sum() / len(r)
    if degree > 2.9 or r.std() < 0.10 * r.mean():
        return
    # White spots on a dark background and blurred lights can have the same
    # silhouette. Require spatial structure inside the arc, with either a
    # textured skin or a compact specular lobe at smaller scales.
    q = (
        a[:, None, None, :2]
        + a[:, None, None, 2, None] * np.linspace(0.12, 0.64, 14)[:, None, None] * u
    ).astype("f")
    inside = (
        cv.remap(
            g,
            q.reshape(len(a), -1, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(-1, 14, len(t))
        .astype("f")
    )
    bright = inside.max((1, 2)) - inside.mean((1, 2))
    if bright.mean() < 17:
        return
    if r.mean() < 10 and bright.mean() < 33:
        return
    if avg.std() > 17 and bright.mean() < 38:
        return
    return a[support.any(1)]


def correct(g, x, y, r):
    # Step outward to the steepest drop or valley, aligning the observed
    # edge offsets with the radial projection of a center correction.
    f = np.linspace(0.35, 1.65, 27)
    q = ([x, y] + r * f[:, None, None] * u).astype("f")
    v = cv.remap(g, q, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
        "f"
    )
    gradient = v[:-4] - v[4:]
    ind = np.arange(4, len(gradient) - 2)
    value = gradient[ind] - (45 * (f[ind + 2] - 1.05) ** 2)[:, None]
    j = ind[np.argmax(value, axis=0)]
    w = np.clip(gradient[j, np.arange(len(t))] / 32, 0, 1)
    offsets = f[j + 2] - 1
    basis = np.column_stack([np.ones(len(u)), u])
    wd = basis.T * w
    dr, dx, dy = np.linalg.solve(wd @ basis + np.eye(3) * 4, wd @ offsets)
    return x + r * dx, y + r * dy, r * (1.09 + dr)


def propose(gray):
    if min(gray.shape) < 24:
        return
    rows = peaks(gray)
    if len(rows) < 3 or (rows[:, 3] > 8).sum() < 2:
        return
    raw = attrs(gray, rows)
    if raw is None or len(supported(raw, 6)) < 6:
        return
    extra = attrs(gray, proposals(gray))
    a = graph(raw if extra is None else np.vstack([raw, extra]))
    chosen = cluster(gray, a)
    if chosen is None:
        return
    for x, y, r, fit, *_ in sorted(chosen, key=lambda a: a[3]):
        x, y, r = correct(gray, x, y, r)
        poly = np.clip([x + 0.5, y + 0.5] + r * u[::2], 0, gray.shape[::-1])
        yield float(fit), [("orange", poly)]
