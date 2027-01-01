"""Fit articulated profiles to oriented edges. The detector consumes a gray frame only."""

from functools import lru_cache
from itertools import pairwise, product

import cv2 as cv
import numpy as np


def blurred(image, sigma):
    return cv.GaussianBlur(image, (0, 0), sigma)


def chain(points, counts):
    """Sample a contour and the unit normal to each segment."""
    result = []
    for ((x, y), (a, b)), count in zip(pairwise(points), counts, strict=True):
        u, v = a - x, b - y
        norm = np.hypot(u, v)
        for t in (np.arange(count) + 0.5) / count:
            result.append([x + u * t, y + v * t, v / norm, -u / norm])
    return np.array(result)


def fields(im):
    """Double angles compare unoriented normals. Single angles reward coherent polarity."""
    a = blurred(im.astype("f"), 0.8)
    u, v = [cv.Sobel(a, cv.CV_32F, i, 1 - i) / 8 for i in (1, 0)]
    g = np.hypot(u, v)
    d = g / (1.0 + blurred(g, 3) + 0.45 * g)
    x = u / (g + 1e-4)
    y = v / (g + 1e-4)
    return np.stack(
        [
            blurred(m * d, 1.1)
            for m in (x * x - y * y, 2 * x * y, x, y, np.ones_like(d))
        ],
        axis=2,
    )


@lru_cache(None)
def pose(shoulder, drift, feet):
    # template in units of 10px per head width
    a = np.linspace(0, 2.25, 14)
    head = np.stack([4.9 * np.sin(a), -5.8 * np.cos(a), np.sin(a), -np.cos(a)], 1)
    out = []
    pts = []
    for side in [-1, 1]:
        offset = drift * side
        # head, shoulder and outside of arm
        p = [
            (3, 5),
            (shoulder * 0.75 + offset * 0.17, 7),
            (shoulder + offset * 0.35, 11),
            (shoulder + offset * 0.75, 19),
            (0.82 * shoulder + offset, 26),
        ]
        leg = [
            p[-1],
            (0.72 * shoulder + offset * 1.3 + feet * 0.27, 35),
            (5 + offset * 1.7 + feet * 0.72, 47),
            (4 + offset * 2 + feet, 58),
        ]
        aa, bb = chain(p, [4, 4, 6, 5]), chain(leg, [5, 6, 6])
        out.extend([a * [side, 1, side, 1] for a in [head, aa, bb]])
        pts.append(np.array(p + leg[1:]) * [side, 1])
    return out, pts


def kernels(lines):
    """Bilinearly distribute an arc over the same grid as the normal field."""
    x, y, u, v = lines.T
    left = int(x.min() // 1) - 1
    top = int(y.min() // 1) - 1
    a, b = min(0, left), min(0, top)
    k = np.zeros((5, int(y.max()) + 2 - b, int(x.max()) + 2 - a), "f")
    for dx, dy in product([0, 1], repeat=2):
        ix = np.floor(x).astype(int) + dx
        iy = np.floor(y).astype(int) + dy
        for i, c in enumerate((u * u - v * v, 2 * u * v, u, v, np.ones_like(u))):
            np.add.at(
                k[i],
                (iy - b, ix - a),
                c * (1 - abs(x - ix)) * (1 - abs(y - iy)) / len(x),
            )
    return k, (-a, -b)


def corr(f, k):
    ka, anchor = k
    s = [
        cv.filter2D(m, -1, kk, anchor=anchor, borderType=cv.BORDER_CONSTANT)
        for m, kk in zip(cv.split(f), ka)
    ]
    return s[0] + s[1] + 0.28 * np.abs(s[2] + s[3]) + 0.06 * s[4]


def samples(f, x, y, pts):
    dx, dy, u, v = pts.T
    # avoid rounding errors
    points = np.stack([x[:, None] + dx, y[:, None] + dy], 2).astype("f")
    a, b, g, h, c = cv.split(cv.remap(f, points, None, cv.INTER_LINEAR))
    signed = g * u + h * v
    score = a * (u * u - v * v) + b * 2 * u * v + 0.06 * c
    return score.mean(1) + 0.28 * abs(signed.mean(1))


def values(f, x, y, arcs):
    left, torso, leg, right, other_torso, other_leg = [
        samples(f, x, y, part) for part in arcs
    ]

    def paired(a, b):
        return 0.375 * (a + b) + 0.25 * np.minimum(a, b)

    head = paired(left, right)
    upper = paired(torso, other_torso)
    lower = paired(leg, other_leg)
    scores = 0.58 * head + 0.28 * upper + 0.14 * lower + 0.1 * np.minimum(upper, head)
    return np.stack([scores, head, upper, lower], axis=1)


@lru_cache(None)
def stances():
    """Hip, inner thigh, shin, sole and outer leg. Coordinates in head diameters."""
    options = []
    for spread, drift, length, shift in product(
        [0.4, 0.8, 1.2, 1.6, 2, 2.4],
        [-1.2, -0.6, 0, 0.6, 1.2],
        [3.5, 4, 4.5, 5],
        [-0.5, 0, 0.5],
    ):
        bottom = length + 2.6
        knee = length * 0.61 + 2.6
        legs = []
        for side in (-1, 1):
            path = np.array(
                [
                    [0, 2.6],
                    [0.04, 4.1],
                    [0.1 + 0.48 * (spread - 0.4), knee],
                    [spread - 0.29, bottom],
                    [spread + 0.32, bottom],
                    [0.91 + 0.48 * (spread - 0.4), knee],
                    [0.88 + 0.16 * (spread - 0.4), 3.6],
                    [0.86, 2.6],
                ]
            )
            path[:, 0] *= side
            path[:, 0] += drift * ((path[:, 1] - 2.6) / length) + shift
            legs.append(path)
        options.append(legs)
    return np.array(options)


def edge_scores(im, paths):
    """Compare all segments in a pose family with the measured local normals."""
    g = fields(im)
    a, b = paths[..., :-1, :], paths[..., 1:, :]
    u, v = np.moveaxis(b - a, -1, 0)
    mag = np.hypot(u, v)
    t = np.linspace(0.05, 0.95, 6)[:, None]
    xy = (a[..., None, :] * (1 - t) + b[..., None, :] * t).astype("f")
    measured = cv.remap(g, xy.reshape(len(paths), -1, 2), None, cv.INTER_LINEAR)
    aa, bb, cc, ee, _ = np.moveaxis(measured.reshape(*xy.shape[:-1], 5).mean(-2), -1, 0)
    power = (aa * (v * v - u * u) - 2 * bb * u * v) / mag**2
    signed = (cc * v - ee * u) / mag
    valid = ((xy >= 0) & (xy < im.shape[1::-1])).all(-1)
    return power, signed, valid.reshape(len(paths), -1).mean(1)


def stance(im, x, y, d):
    paths = stances() * d + [x, y]
    power, signed, visible = edge_scores(im, paths)
    score = power + 0.32 * abs(signed)
    sides = (score[:, :, :3].mean(2) + score[:, :, 4:].mean(2)) / 2
    total = (
        0.4 * sides.mean(1)
        + 0.3 * sides.min(1)
        + 0.18 * score[:, :, 2:5:2].mean((1, 2))
        + 0.12 * score[:, :, 3].mean(1)
    )
    total *= visible**2
    j = total.argmax()
    return total[j], paths[j], sides[j]


def neck(im, x, y, diameter):
    """A closed disc or window keeps its rim across the chin. A neck interrupts it."""
    theta = np.linspace(-np.pi, np.pi, 30, endpoint=False)
    r = np.array([0.35, 0.84])[:, None] * diameter
    xx = x + r * np.sin(theta)
    yy = y - r * 1.15 * np.cos(theta)
    inner, outer = cv.remap(
        im.astype("f"), xx.astype("f"), yy.astype("f"), cv.INTER_LINEAR
    )
    delta = outer - inner
    cap = delta[5:26].mean()
    bottom = np.r_[delta[:5], delta[26:]].mean()
    if abs(cap) > 12 and delta[5:26].std() < 0.5 * abs(cap) and bottom / cap < 0.2:
        return "open"
    if abs(cap) > 30 and delta[5:26].std() < 0.75 * abs(cap) and bottom / cap > 0.85:
        return "closed"
    if abs(cap) > 20 and delta[5:26].std() < 0.73 * abs(cap) and bottom / cap < 1.1:
        return "ambiguous"
    return None


def directional_balance(im, x, y, d):
    """Reject vertical ridges that extend continuously across the neck and shoulders."""
    crop = im[
        max(0, round(y - 0.4 * d)) : round(y + 2.45 * d),
        max(0, round(x - 1.1 * d)) : round(x + 1.1 * d),
    ].astype("f")
    dy, dx = np.gradient(crop)
    return np.sum(abs(dy)) / max(1, np.sum(abs(dx)))


def portrait(im, x, y, d):
    """For large cropped figures test the top arc separately from vertical edges."""
    scale = 12 / d
    small = cv.resize(im, None, fx=scale, fy=scale)
    f = fields(small)
    cap = pose(10, 0, 0)[0]
    crest = np.concatenate([cap[0][:5], cap[3][:5]]) * [1.2, 1.2, 1, 1]
    score = samples(f, np.array([x * scale]), np.array([y * scale]), crest)[0]
    a, b = round(x * scale), round(y * scale)
    inside = small[b - 3 : b + 6, a - 4 : a + 5]
    return score > 0.8 and inside.std() > 10


def proposals(im, report):
    """Search scales for a crown first. Only test bodies at local maxima."""
    cap = pose(10, 0, 0)[0]
    template = kernels(np.concatenate([cap[0], cap[3]]))
    report.update(
        crowns=0, neck_openings=0, closed_heads=0, cropped_heads=0, upper_bodies=0
    )
    for diameter in (6, 7.5, 9, 11, 13.5, 16, 19, 22, 26, 30, 35, 40, 46, 53):
        if diameter * 2.7 > im.shape[0]:
            break
        scale = 10 / diameter
        img = cv.resize(
            im,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_CUBIC if scale > 1 else cv.INTER_AREA,
        )
        f = fields(img)
        head = corr(f, template)
        peaks = cv.dilate(head, np.ones((5, 5), "u1")) == head
        # A weaker or closed head boundary needs space to verify the whole
        # figure. Never accept a closed oval and shoulders alone.
        check_stance = (
            diameter >= 0.065 * max(im.shape) and 5.9 * diameter < im.shape[0]
        )
        y, x = np.where(peaks & (head > (0.38 if check_stance else 0.65)))
        report["crowns"] += len(x)
        good = []
        modes = []
        for j in range(len(x)):
            if y[j] < 5 or y[j] + 21 > len(img):
                continue
            mode = neck(im, x[j] / scale, y[j] / scale, diameter)
            if (
                mode
                and diameter >= 0.1 * max(im.shape)
                and 21 <= len(img) - y[j] < 56
                and 7 < x[j] < img.shape[1] - 7
                and head[y[j], x[j]] > 0.65
            ):
                mode = "cropped"
                report["cropped_heads"] += 1
            elif mode == "open" and head[y[j], x[j]] > 0.78 and y[j] + 26 <= len(img):
                report["neck_openings"] += 1
            elif (
                mode == "closed"
                and check_stance
                and y[j] + 59 <= len(img)
                and 11 < x[j] < img.shape[1] - 11
            ):
                report["closed_heads"] += 1
            else:
                continue
            good.append(j)
            modes.append(mode)
        if not good:
            continue
        x, y = x[good], y[good]
        opt = np.zeros((len(x), 7))
        for width, tilt, feet in product([7, 10, 13], [-5, 0, 5], [0, 9]):
            arcs, _ = pose(width, tilt, feet)
            vals = values(f, x, y, arcs)
            keep = vals[:, 0] > opt[:, 0]
            opt[keep, :4] = vals[keep]
            opt[keep, 4:] = width, tilt, feet
        for j, (score, crown, upper, lower, width, tilt, feet) in enumerate(opt):
            mode = modes[j]
            a, b = x[j] / scale, y[j] / scale
            if mode == "cropped":
                if (
                    crown < 0.68
                    or upper < 0.18
                    or crown + 0.65 * upper + 0.12 * lower < 0.9
                ):
                    continue
                if not portrait(im, a, b, diameter):
                    continue
            elif mode == "closed":
                if upper < 0.24 or lower < 0.22 or crown < 0.4:
                    continue
            elif upper < 0.24 or crown < 0.85:
                continue
            if directional_balance(im, a, b, diameter) < 0.6:
                continue
            report["upper_bodies"] += 1
            yield score, a, b, diameter, (width, tilt, feet), lower, mode


@lru_cache(None)
def shoulder_paths():
    paths = []
    for neck, width, flank, drift in product(
        [0.48, 0.68, 0.86], [0.8, 1.0, 1.2, 1.4], [-0.24, 0, 0.26], [-0.25, 0, 0.25]
    ):
        paths.append(
            [
                [0.28, neck],
                [width - 0.14, neck + 0.27],
                [width, neck + 0.61],
                [width + drift, 2.18],
                [width + drift + flank, 3.35],
            ]
        )
    return np.array(paths)


def torso(im, x, y, d):
    """Refit the two sides independently when the lower body leaves the frame."""
    paths = shoulder_paths()
    best = []
    for sign in [-1, 1]:
        outlines = paths * [sign * d, d] + [x, y]
        power, signed, visible = edge_scores(im, outlines)
        edges = power + 0.3 * abs(signed)
        score = (
            0.45 * edges[:, 0]
            + 0.15 * edges[:, 1]
            + 0.32 * edges[:, 2]
            + 0.08 * edges[:, 3]
        )
        score += 0.1 * abs(signed.mean(1))
        scores = score * visible**2
        j = scores.argmax()
        side = outlines[j]
        if (len(im) - y) < 4.3 * d and edges[j, 3] > 0.04:
            side[-1, 1] = len(im)
        best.append((side, score[j]))
    (left, a), (right, b) = best
    return np.vstack([left, right[::-1]]), min(a, b)


def articulated(im, report):
    """Return the supported portions of each pose, keeping the stance editable."""
    keep = []
    for score, x, y, d, params, lower, mode in sorted(
        proposals(im, report), reverse=True
    ):
        if any(np.hypot(x - a, y - b) < max(d, c) for a, b, c in keep):
            continue
        support, legs, sides = stance(im, x, y, d)
        if mode == "closed":
            # Flat parallel stripes support both legs at every offset.
            # A head needs a substantial contrast break below the chin.
            strip = im[
                round(y - 0.25 * d) : round(y + 1.4 * d),
                round(x - 0.25 * d) : round(x + 0.25 * d),
            ]
            contrast = abs(
                strip[: round(0.5 * d)].mean() - strip[-round(0.5 * d) :].mean()
            )
            if contrast < 0.45 * np.ptp(strip) or contrast < 24:
                continue
        if mode == "closed" and (support < 0.29 or min(sides) < 0.2):
            continue
        if lower <= 0.1 or support < 0.17 or min(sides) < 0.09:
            legs = []
        if mode == "cropped":
            body, shoulders = torso(im, x, y, d)
            if shoulders < 0.12:
                continue
        else:
            _, (left, right) = pose(*params)
            body = np.vstack((left[:5], right[:5][::-1])) * d / 10 + [x, y]
        keep.append((x, y, d))
        theta = np.arange(10) * np.pi / 5
        head = np.column_stack((0.49 * np.sin(theta), -0.58 * np.cos(theta))) * d + [
            x,
            y,
        ]
        yield (
            body,
            head,
            legs,
            {
                "fit": round(float(score), 3),
                "lower_support": round(float(support), 3),
                "head_test": mode,
                "partial": len(legs) == 0,
            },
        )
        if len(keep) >= 4:
            break
