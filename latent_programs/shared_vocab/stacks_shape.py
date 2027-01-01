"""Repeated spines in an upright row or a horizontal stack."""

from itertools import pairwise

import cv2 as cv
import numpy as np


def features(rgb):
    a = rgb.astype("f")
    return np.stack([a.mean(2), a[:, :, 0] - a[:, :, 1], a[:, :, 2] - a[:, :, 1]], 2)


def peaks(a, lengths=(9, 15, 24, 39)):
    """Long-axis smoothing distinguishes persistent seams from isolated marks."""
    dy = np.abs(cv.Sobel(a, cv.CV_32F, 0, 1, ksize=1) * 0.5)
    h, w = a.shape[:2]
    found = []
    for d in lengths:
        width = min(53, 2 * d + 1)
        if 1.25 * d >= h or width >= w:
            continue
        u = cv.blur(a, (1, d))
        # Across adjacent books, both luminance and chroma often change.
        p = np.abs(np.diff(u, axis=1))
        across = cv.blur(np.minimum(p, 40), (width, 1))
        vertical = cv.blur(np.minimum(dy, 36), (width, d))[:, :-1]
        chrom = across[:, :, 1] + across[:, :, 2]
        score = (chrom + 0.52 * across[:, :, 0]) / (
            ((vertical[:, :, 0] + vertical[:, :, 1] + vertical[:, :, 2]) / 3) + 4
        ) ** 0.7
        score[: d // 2] = 0
        score[-d // 2 :] = 0
        score[:, : width // 2] = 0
        score[:, -width // 2 :] = 0
        y, x = np.where(
            (score > 2.2) & (score == cv.dilate(score, np.ones((d, width), "u1")))
        )
        for j in np.argsort(-score[y, x])[:4]:
            found.append((float(score[y[j], x[j]]), x[j], y[j], d))
    return sorted(found, reverse=True)[:10]


def measure(a, seed):
    """Estimate common ends and identify independently supported seams."""
    score, x, y, d = seed
    h, w = a.shape[:2]
    rr = min(27, d + 1)
    left = max(0, x - rr)
    u = min(w, x + rr + 1)
    top = max(0, y - d)
    end = min(h, y + d + 1)
    z = a[top:end, left:u]
    mid = y - top
    # Find where the row ceases to exhibit coherent transverse gradients.
    dy = np.abs(np.diff(z, axis=0))
    dx = np.diff(z, axis=1)
    band = dx[mid - d // 2 : mid + d // 2 + 1].mean(0)
    mag = np.linalg.norm(band, axis=1)
    active = mag > 15
    if active.sum() < 5:
        return
    sim = np.sum(dx * band, axis=2) / (mag + 1)
    corr = np.minimum(sim[:, active], 60).mean(1)
    edge = dy.clip(0, 80).mean((1, 2))
    upper = edge + 0.65 * np.diff(corr)
    lower = edge - 0.65 * np.diff(corr)
    t = 1 + upper[: mid - d // 4].argmax()
    b = 1 + mid + d // 4 + lower[mid + d // 4 :].argmax()
    if b - t < 6 or b - t > 1.8 * d:
        return
    mean = z[t:b].mean(0)
    chrom = mean[:, 1:]
    sdev = np.linalg.svd(chrom - chrom.mean(0), compute_uv=False) / np.sqrt(len(mean))
    seam = np.diff(mean, axis=0)
    amp = np.linalg.norm(seam, axis=1)
    resp = (dx[t:b] * seam).sum(2) / (amp + 1)
    reliable = (resp > 7).mean(0)
    valid = (amp > 18) & (reliable > 0.5)
    opposite = (seam[:-1] * seam[1:]).sum(1) < 0
    valid[1:] &= opposite | (amp[1:] > amp[:-1])
    valid[:-1] &= opposite | (amp[:-1] >= amp[1:])
    cuts = np.where(valid)[0]
    if len(cuts) < 5:
        return
    gaps = np.diff(cuts)
    narrow = ((gaps >= max(1, 0.07 * (b - t))) & (gaps <= 0.46 * (b - t))).sum()
    if narrow < 3:
        return
    power = np.abs(seam).mean(0) / (np.abs(dx[t:b]).mean((0, 1)) + 1)
    period = max(abs((seam[i:] * seam[:-i]).sum()) for i in range(2, 9)) / (
        (seam**2).sum() + 1
    )
    return np.array(
        [
            score,
            left,
            t + top,
            u,
            b + top,
            sdev[0],
            sdev[1],
            power[0],
            power[1:].mean(),
            reliable[cuts].mean(),
            period,
            dy[t : b - 1].mean(),
            len(cuts),
            narrow,
            edge[t - 1],
            edge[b - 1],
            abs(seam).mean(),
            np.std(mean[:, 0]),
        ]
    ), cuts + left


def line(a, position, t, b):
    """Track one boundary between the two measured ends of the binding."""
    # The mean transition fixes the sign even if a title interrupts the edge.
    x = int(position)
    chosen = np.diff(a[t:b, x : x + 2], axis=1)[:, 0].mean(0)
    magnitude = np.linalg.norm(chosen)
    radius = min(3, max(1, (b - t) // 12))
    left = max(0, x - radius)
    window = a[t:b, left : x + radius + 2]
    projection = (np.diff(window, axis=1) @ chosen) / (1 + magnitude)
    xx = np.arange(left + 1, left + 1 + projection.shape[1])
    weight = projection.clip(0, 100) * np.exp(
        -0.5 * ((xx - x - 1) / (0.75 * radius)) ** 2
    )
    strength = weight.sum(1)
    mask = strength > 9
    if mask.mean() < 0.5:
        return
    center = (weight[mask] @ xx) / strength[mask]
    v = np.linspace(-0.5, 0.5, b - t)[mask]
    fit = (
        (v - v.mean()) @ (center - center.mean()) / (0.2 + np.sum((v - v.mean()) ** 2))
    )
    middle = center.mean() - fit * v.mean()
    return (middle, fit, float(mask.mean()), float(magnitude))


def volumes(a, row, peaks):
    t, b = map(int, (row[2], row[4]))
    h = b - t
    for start, r in pairwise(peaks):
        if not max(1.25, h * 0.095) <= r - start <= 0.47 * h:
            continue
        q = a[:, start + 1 : r + 1]
        transition = np.linalg.norm(np.diff(q.mean(1), axis=0), axis=1)
        window = max(2, round(0.19 * h))
        low = max(0, t - window - 1)
        roof = 1 + low + transition[low : t + window].argmax()
        base = b - window + transition[b - window - 1 : b + window].argmax()
        if not 0.69 * h <= base - roof <= 1.36 * h:
            continue
        ends = min(transition[roof - 1], transition[base - 1])
        if ends < 12:
            continue
        left = line(a, start, roof, base)
        right = line(a, r, roof, base)
        if left is None or right is None:
            continue
        x, dx, p, m = left
        y, dy, f, n = right
        if y - x < 1.1 or not 2.0 < (base - roof) / (y - x) < 10 or abs(dx - dy) > 1.5:
            continue
        # Use a shared slope to avoid crosses when a sliver of print obscures one end.
        slope = (dx + dy) / 4
        box = np.array(
            [[x - slope, roof], [y - slope, roof], [y + slope, base], [x + slope, base]]
        )
        strength = min(m, n, ends) * min(p, f)
        yield float(strength), box, float(min(p, f))


def upright(a, row, peaks):
    out = []
    for strength, box, pers in volumes(a, row, peaks):
        if strength < 19 or pers < 0.87:
            continue
        if np.ptp(box[:, 0]) < 0.15 * np.ptp(box[:, 1]):
            continue
        outline = np.clip(box / a.shape[1::-1], 0, 1)
        out.append(
            (
                strength,
                [("book", outline)],
                "a binding between adjacent persistent seams with individual end cuts",
                {
                    "method": "aligned edges in luminance and color",
                    "edge_support": pers,
                    "horizontal_stack": False,
                },
            )
        )
    # A pair alone is easily confused with the uprights of the cabinet.
    return out if len(out) >= 3 else []


def plausible(row, horizontal):
    (
        score,
        _left,
        t,
        _u,
        b,
        _major,
        minor,
        light,
        color,
        persist,
        period,
        grain,
        count,
        narrow,
        roof,
        foot,
        change,
        _spread,
    ) = row
    if horizontal:
        return (
            score > 4.8
            and b - t > 26
            and minor > 12
            and light > 0.47
            and color > 0.51
            and persist > 0.61
            and period < 0.35
            and 3 < grain < 15
            and count >= 9
            and min(roof, foot) > 14
        )
    return (
        score > 5.5
        and minor > 6
        and light > 0.7
        and color > 0.66
        and persist > 0.78
        and period < 0.44
        and 3 < grain < 12
        and count >= 6
        and narrow >= 5
        and min(roof, foot) > 10
        and change > 12
    )


def context(a, row):
    left, t, u, b = map(int, row[1:5])
    h = b - t
    profile = a[t:b, left:u]
    # The aligned columns should not continue through the top and bottom.
    v = a[max(0, t - 5) : min(len(a), b + 5), left:u]
    vt = t - max(0, t - 5)
    horizontal = np.linalg.norm(np.diff(v, axis=1), axis=2)
    seam = horizontal[vt : vt + h].mean()
    esc = np.r_[horizontal[:vt], horizontal[vt + h :]]
    if len(esc) < 2:
        return [0] * 5
    border = np.linalg.norm(np.diff(v, axis=0), axis=2)
    thin = esc.mean(1).min() / seam
    quiet = esc.mean() / seam
    # Chromatic changes along the support have to vary in direction.
    chrom = np.diff(profile.mean(0)[:, 1:], axis=0)
    sing = np.linalg.svd(chrom, compute_uv=False) / np.sqrt(len(chrom))
    lum = profile[:, :, 0]
    graystep = abs(np.diff(lum.mean(0))).mean()
    ystep = abs(np.diff(lum, axis=0)).mean()
    end = np.minimum(border[vt - 1], border[vt + h - 1])
    return [thin, quiet, sing[1], graystep / (ystep + 1), (end > 17).mean()]


def qualified(row, turn, c):
    (
        _score,
        _left,
        t,
        _u,
        b,
        major,
        minor,
        _light,
        _color,
        _persist,
        period,
        grain,
        _count,
        _narrow,
        _roof,
        _foot,
        _change,
        _spread,
    ) = row
    thin, quiet, c2, ratio, ends = c
    if turn:
        return b - t > 32 and quiet < 0.55 and thin < 0.3 and ends > 0.42
    shelf = (
        quiet < 0.42
        and thin < 0.34
        and ratio > 1.55
        and c2 > 6
        and major < 4.5 * minor
        and period < 0.39
        and b - t >= 9
        and ends > 0.36
    )
    return shelf and ratio < 4.5 and grain < 9


def horizontal(a, seed):
    # A long stack can have two intensity edges on each side of a title.
    # Use robust changes over the central span of the volumes.
    _, x, y, d = seed
    t = max(0, y - round(d * 0.46))
    b = min(len(a), y + round(d * 0.46))
    origin = max(0, x - round(d * 0.85))
    r = min(a.shape[1], x + round(d * 0.95))
    q = a[t:b, origin:r]
    step = np.diff(q, axis=1)
    power = np.linalg.norm(step, axis=2)
    strength = np.minimum(power, 100).mean(0)
    pers = (power > 25).mean(0)
    response = np.convolve(strength, [0.22, 0.56, 0.22], mode="same")
    key = response + 20 * pers
    cuts = []
    for j in np.argsort(-key):
        if key[j] < 54 or pers[j] < 0.64:
            continue
        if all(abs(k - j) >= 0.124 * d for k in cuts):
            cuts.append(j)
    if len(cuts) < 5:
        return []
    cuts = np.array(sorted(cuts)) + origin
    out = []
    for left, right in pairwise(cuts):
        if not 0.1 * d < right - left < 0.43 * d:
            continue
        z = a[:, left + 1 : right + 1]
        fall = np.linalg.norm(np.diff(z.mean(1), axis=0), axis=1)
        low = max(0, t - d // 3)
        high = min(len(fall), b + d // 4)
        top = low + np.argmax(fall[low : y - d // 4]) + 1
        bot = y + d // 4 + np.argmax(fall[y + d // 4 : high]) + 1
        if min(fall[top - 1], fall[bot - 1]) < 17:
            continue
        if not 0.75 * d <= bot - top < 1.58 * d:
            continue
        q = np.array(
            [
                [left + 0.7, top],
                [right + 1.3, top],
                [right + 1.3, bot],
                [left + 0.7, bot],
            ]
        )
        outline = np.clip(q[:, ::-1] / a.shape[:2], 0, 1)
        val = min(key[left - origin], key[right - origin])
        out.append(
            (
                float(val),
                [("book", outline)],
                "aligned spine edges across a stack with separately measured ends",
                {"method": "repeated edge localization", "horizontal_stack": True},
            )
        )
    return out if len(out) > 2 else []


def detect(gray, image=None):
    """Use RGB for both relative luminance and chroma on the unpadded frame."""
    if image is None or min(gray.shape) < 20:
        return []
    if max(gray.shape) > 160:
        gray = cv.resize(
            gray,
            tuple(max(1, round(160 * v / max(gray.shape))) for v in gray.shape[::-1]),
            interpolation=cv.INTER_AREA,
        )
    rgb = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    z = features(rgb)
    found = []
    for turn, q in enumerate((z, z.transpose(1, 0, 2))):
        for seed in peaks(q, (39,) if turn else (9, 15)):
            if seed[0] < (4.8 if turn else 5.5):
                break
            item = measure(q, seed)
            if item is None:
                continue
            row, cuts = item
            if not plausible(row, turn):
                continue
            if not qualified(row, turn, context(q, row)):
                continue
            found.extend(horizontal(q, seed) if turn else upright(q, row, cuts))
    out = []
    for ds in sorted(found, key=lambda d: -d[0]):
        q = ds[1][0][1]
        if any(overlap(q, o[1][0][1]) for o in out):
            continue
        out.append(ds)
    return out


def overlap(a, b):
    corner = np.maximum(a.min(0), b.min(0))
    end = np.minimum(a.max(0), b.max(0))
    return np.prod((end - corner).clip(0)) > 0.45 * min(
        np.prod(np.ptp(a, axis=0)), np.prod(np.ptp(b, axis=0))
    )
