"""Trace a foreshortened umbrella from its alternating fabric panels.

The hub and rim need not share a projected center. Search for four periods
of alternating contrast, then check whether the same angular pattern holds
along multiple radii before tracing the visible end of each panel.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np

RULE = "Eight alternating radial panels converging on a displaced canopy hub"
theta = np.arange(48) * np.pi / 24


@lru_cache(None)
def kernel(off, aspect):
    v, u = np.mgrid[-8:9, -8:9] / 8
    r = np.sqrt(u * u + ((v - off) / aspect) ** 2)
    # continuous polar angles corrected for displaced hub via positive root
    vv = v / aspect
    c = off / aspect
    dist = (np.sqrt(vv * vv + (1 - c * c) * u * u) - c * vv) / (1 - c * c)
    theta = np.arctan2(u, vv - c * dist)
    m = ((r <= 1) & (dist > 0.15)).astype("f")
    c4 = np.cos(4 * theta) * m
    s4 = np.sin(4 * theta) * m
    n = m.sum()

    def norm(t):
        x = t - m * t.sum() / n
        return (x / np.sqrt((x * x).sum() * n)).astype("f")

    return m / n, norm(c4), norm(s4)


def seeds(g):
    for R in (13, 21, 34):
        h, w = g.shape
        im = cv.resize(
            g, (round(8 * w / R), round(8 * h / R)), interpolation=cv.INTER_AREA
        ).astype("f")
        for off, a in [(0.27, 0.6), (0.0, 0.92)]:
            m, c, s = kernel(off, a)
            x = cv.filter2D(im, -1, c)
            y = cv.filter2D(im, -1, s)
            mu = cv.filter2D(im, -1, m)
            var = np.maximum(0, cv.filter2D(im * im, -1, m) - mu * mu)
            val = cv.magnitude(x, y) / np.sqrt(var + 29**2)
            u, v = np.where(
                (val > 0.49) & (val == cv.dilate(val, np.ones((7, 7), "u1")))
            )
            for j, k in zip(u, v):
                yield (
                    float(val[j, k]),
                    (k + 0.5) * w / im.shape[1],
                    (j + 0.5) * h / im.shape[0],
                    R,
                    off,
                    a,
                )


@lru_cache(None)
def models():
    tilt, ratio, offset, dx, dy = np.meshgrid(
        [-0.4, -0.2, 0, 0.2, 0.4],
        [0.57, 0.85],
        [0.24, 0.36],
        [-0.075, 0, 0.075],
        [-0.075, 0, 0.075],
    )
    t = tilt.ravel()
    a = ratio.ravel()
    d = offset.ravel()
    u = np.sin(theta)[None, :]
    v = d[:, None] + a[:, None] * np.cos(theta)
    x = u * np.cos(t[:, None]) - v * np.sin(t[:, None])
    y = u * np.sin(t[:, None]) + v * np.cos(t[:, None])
    center = np.stack([dx.ravel(), dy.ravel()], axis=1)
    axes = np.stack([x, y], axis=2)
    m = (
        center[:, None, None, :]
        + axes[:, None, :, :] * np.arange(0.25, 1.51, 0.15)[None, :, None, None]
    )
    return m.astype("f"), center, axes


def alternating(profile, axis):
    """Each bright panel should exceed both adjacent dark panels."""
    # 48 rays per circle and six rays per half period. Ignore seams.
    peak = int(np.rint(np.angle(axis) * 6 / np.pi))
    bins = peak + 6 * np.arange(8)[:, None] + np.arange(-2, 3)
    panel = profile[bins % 48].mean(axis=1)
    minimum = 0.15 * abs(axis)
    return bool(
        np.all(panel[::2] > np.maximum(panel[1::2], np.roll(panel[1::2], 1)) + minimum)
    )


def fits(rgb, item):
    """Fit the fourth angular harmonic to each tilted, displaced fan."""
    x, y, r = item[1:4]
    m, _, _ = models()
    pts = m * r + [x - 0.5, y - 0.5]
    pix = (
        cv.remap(
            rgb,
            pts.astype("f").reshape(-1, 48, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .astype("f")
        .reshape(*m.shape[:-1], 3)
    )
    z = pix.mean(3)
    beta = np.exp(4j * theta)
    proj = z @ beta / 24
    axis = proj[:, :5].mean(1)
    m = np.real(beta[None, :] * np.conj(axis[:, None]))
    err = (z[:, :5] - m[:, None, :]).std((1, 2))
    steady = z[:, :5].std(1).mean(1)
    aligned = (proj * np.conj(axis[:, None])).real / (abs(axis[:, None]) + 1)
    avg = pix[:, :5].mean(1)
    chroma = avg - avg.mean(2, keepdims=True)
    color = np.sqrt(np.mean(np.abs(chroma.transpose(0, 2, 1) @ beta / 24) ** 2, 1))
    energy = abs(axis)
    merit = (energy + color * 0.65) / (20 + err + steady)
    k = merit.argmax()
    # Strong periodicity can come from fewer than eight panels, e.g. lettering.
    value = merit[k] if alternating(z[k, :5].mean(0), axis[k]) else 0.0
    return value, k, energy[k], color[k], steady[k], aligned[k, :5]


def edge(rgb, item, k):
    """Stop a spoke after a sustained departure from its panel material."""
    x, y, r = item[1:4]
    _, c, a = models()
    rad = np.arange(0.23, 3.02, 0.07)
    xy = np.array([x - 0.5, y - 0.5]) + r * (c[k] + rad[:, None, None] * a[k])
    pix = cv.remap(
        rgb, xy.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")
    ref = pix[:7].mean(0)
    delta = np.sqrt(np.mean((pix - ref[None, :, :]) ** 2, axis=2))
    broken = (delta > 45) & (np.roll(delta, -1, 0) > 45)
    broken[:6] = False
    broken[-1] = True
    extent = rad[broken.argmax(0)]
    return extent


def detect(gray, image=None):
    """Measure a separate editable outline at each independently supported hub."""
    if image is None or min(gray.shape) < 32:
        return []
    h, w = gray.shape
    rgb = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    accepted = []
    for item in seeds(gray):
        _, x, y, r, d, b = item
        if (
            min(x, w - x) < 0.55 * r
            or y < (b - d) * r * 0.63
            or h - y < 0.7 * r * (b + d)
        ):
            continue
        score, k, strength, color, steady, rays = fits(rgb, item)
        # Require the alternation to remain in phase even near the hub.
        # Gaps between printed letters can mimic a fan farther out.
        if score < 0.71 or rays.min() < (2 / 3) * strength or steady > 26:
            continue
        if color < 18 and strength < 80:
            continue
        # Smooth across nearby angles so a single panel seam or feature on
        # the background does not drag the whole outline to its position.
        extent = edge(rgb, item, k)
        _, c, a = models()
        directions = np.arange(0, 48, 4)
        neighborhood = extent[(directions[:, None] + np.arange(-4, 5)) % 48]
        radii = np.percentile(neighborhood, 75, axis=1).clip(0.85, 2.45)
        hub = [x, y] + r * c[k]
        poly = np.clip((hub + r * radii[:, None] * a[k, directions]) / [w, h], 0, 1)
        accepted.append((float(score), hub, r, poly))
    found = []
    seen = []
    for score, hub, r, poly in sorted(accepted, key=lambda q: -q[0]):
        if any(np.linalg.norm(hub - z) < 0.8 * max(r, v) for z, v in seen):
            continue
        seen.append((hub, r))
        found.append(
            (score, [("umbrella", poly)], RULE, {"angular_fit": round(score, 4)})
        )
    return found
