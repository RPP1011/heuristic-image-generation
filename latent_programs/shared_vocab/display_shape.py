"""Find framed displays from the light profile across their four edges.

The same brightness contour search seeds laptops and fixed displays. Here a
projecting keyboard deck counts against a proposal. Look for a lit image
across a dark bezel or a dark case on a narrow central stand.
"""

import numpy as np

from .notebook_shape import _deck, _read, _sample, _screens
from .pedestal_shape import support
from .window_shape import grid


def _profiles(gray, q):
    # Each profile goes from the screen towards the surroundings. Measure
    # the darkest continuous strip near each side, allowing unequal bezels.
    side = np.roll(q, -1, axis=0) - q
    normal = side[:, ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    along = np.linspace(0.09, 0.91, 24)[None, :, None]
    pts = q[:, None] + side[:, None] * along
    distances = np.arange(-4, 11, 0.5)[None, :, None, None]
    z = pts[:, None] + distances * normal[:, None, None]
    samples = _read(gray, z.reshape(-1, 24, 2)).reshape(z.shape[:-1])
    k = samples.mean(2)[:, 6:18].argmin(1) + 6
    return samples, k, normal


def _below(gray, q, start, end):
    c, d = q[2:]
    u = c - d
    v = np.array([-u[1], u[0]])
    x = np.linspace(-0.4, 0.4, 41)[None, :, None]
    y = np.linspace(start, end, 15)[:, None, None]
    return _read(gray, (c + d) / 2 + u * x + v * y)


def _stand(gray, q):
    """Require a sustained dark neck with exposed background on both sides."""
    strip = _below(gray, q, 0.04, 0.24)
    gap = np.minimum(strip[:, 4:13].mean(1), strip[:, 28:-4].mean(1))
    return (gap - strip[:, 18:23].mean(1) > 25).sum() >= 4


def _shift(q, normal, offsets):
    # Apply the two adjacent edge measurements at each corner.
    edges = normal * offsets[:, None]
    return q + edges + np.roll(edges, 1, axis=0)


def _inset(gray, outline, normal):
    # If the contour followed the casing rather than the picture, locate
    # the strongest interior transition one to three pixels from each edge.
    samples, _, _ = _profiles(gray, outline)
    level = samples[:, :9].mean(2)
    inner = abs(level[:, 4:] - level[:, :-4]).argmax(1)
    return _shift(outline, normal, -3 + 0.5 * inner)


def _measure(gray, q):
    a, b, c, d = q
    u = (b - a + c - d) / 2
    v = (d - a + c - b) / 2
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if (
        not 1.22 < w / h < 1.98
        or abs(u @ v) > 0.22 * w * h
        or abs(v[0]) > 0.15 * w
        or gray.shape[0] - q[:, 1].max() < 0.23 * w
    ):
        return
    samples, k, normal = _profiles(gray, q)
    rim = samples[np.arange(4), k]
    border = rim.mean(1)
    rise = samples[np.arange(4), k + 6].mean(1) - border
    interior = _sample(gray, q)[2:-2, 3:-3]
    if (
        w >= 30
        and rise.min() > 30
        and border.max() < 75
        and rim.std() < 25
        and k.mean() < 12
        and interior.mean() < 65
        and _stand(gray, q)
    ):
        score = rise.mean() / 255
        outline = _shift(q, normal, k * 0.5 - 3.25)
        screen = _inset(gray, outline, normal)
        return score, outline, screen, True

    step = samples[:, :5].mean((1, 2)) - border
    contrast = interior.mean() - rim.mean()
    bright = np.percentile(interior, 95)
    if (
        contrast < 80
        or step.min() < 30
        or bright < 150
        or border.max() > 0.45 * interior.mean() + 15
        or rim.std() > 0.16 * contrast + 5
        or interior.std() < 11
        or (interior > 248).mean() > 0.88
        or k.mean() < 8
        or k.std() > 3
    ):
        return
    # A full-height vertical divider favors a window. Require some relief
    # under the panel as well, to avoid a frame on a bare wall.
    bars = np.minimum(interior[:, :-6], interior[:, 6:]) - interior[:, 3:-3]
    if (bars > 40).mean(0).max() > 0.9:
        return
    below = _below(gray, q, 0.14, 0.32)
    if below.std(1).mean() < 0.06 * below.mean() + 1:
        return
    # At small scales or with a weak casing only accept corroborated
    # proposals in a row of displays. A high dynamic range picture in a
    # dark room may have little contrast at the outside of the bezel.
    strong = (
        w >= 35
        and rim.std() < 18
        and (
            ((rise > 6).sum() >= 3 and rise.min() > -12)
            or (
                interior.std() > 40
                and bright > 225
                and (rise > 2).sum() >= 2
                and rise.max() > 8
            )
        )
    )
    if not strong and (rise > 6).sum() < 3:
        return
    score = (contrast + step.mean() - rim.std()) / 510
    margin = np.clip(k * 0.5 - 3.5, 1.5, 0.08 * w + 1)
    outline = _shift(q, normal, margin)
    return score, outline, q, strong


def _neighbors(q, p):
    w, h = np.ptp(q, axis=0)
    u, v = np.ptp(p, axis=0)
    dx, dy = abs(q.mean(0) - p.mean(0))
    return (
        0.65 < w / u < 1.55
        and 0.65 < h / v < 1.55
        and 0.45 * (u + w) < dx < 1.25 * (u + w)
        and dy < 0.45 * (h + v)
    )


def _light_frames(gray, anchors):
    """Search beside supported displays for light casings outlined by a dark lip."""
    for q in grid(gray):
        w, h = np.ptp(q, axis=0)
        if not 1.16 * h < w < 2 * h or not any(_neighbors(p, q) for p in anchors):
            continue
        samples, k, normal = _profiles(gray, q)
        dark = samples[np.arange(4), k].mean(1)
        bright = samples[:, 4:15].mean(2).max(1)
        if bright.min() < 165 or (bright - dark).min() < 42:
            continue
        interior = _sample(gray, q)[2:-2, 3:-3]
        if interior.std() < 30 or interior.mean() < 95 or _deck(gray, q) is not None:
            continue
        outline = _shift(q, normal, np.maximum(0, k * 0.5 - 4))
        screen = _inset(gray, outline, normal)
        yield (bright - dark).mean() / 255, outline, screen, True


def _stacked(q, other):
    size = np.ptp(q, axis=0)
    w, h = size
    dx, dy = abs(q.mean(0) - other.mean(0))
    return (
        dx < 0.2 * w
        and 0.9 * h < dy < 1.3 * h
        and np.all(abs(np.ptp(other, axis=0) - size) < 0.2 * size)
    )


def propose(gray):
    quads = list(_screens(gray))
    measured = [r for q in quads if (r := _measure(gray, q)) is not None]
    if not measured:
        return
    # A deck on a different threshold contour of the same screen is
    # sufficient evidence for a laptop. Ignore it on neighboring screens.
    hinges = [q for q in quads if _deck(gray, q) is not None]
    candidates = [
        r
        for r in measured
        if not any(
            np.linalg.norm(r[2].mean(0) - hinge.mean(0)) < 0.25 * np.ptp(hinge[:, 0])
            for hinge in hinges
        )
    ]
    # Reject aligned panes, including a third frame directly beside them.
    panes = [
        q
        for _, _, q, _ in candidates
        if any(_stacked(q, p) for _, _, p, _ in candidates)
    ]
    candidates = [
        r
        for r in candidates
        if not any(
            np.linalg.norm(r[2].mean(0) - p.mean(0)) < 1.3 * np.ptp(p[:, 0])
            for p in panes
        )
    ]
    candidates = [
        r
        for r in candidates
        if r[3] or any(_neighbors(r[2], p) for _, _, p, _ in candidates)
    ]
    if candidates:
        anchors = [r[1] for r in candidates]
        candidates.extend(_light_frames(gray, anchors))
    seen = []
    for score, outline, screen, _ in sorted(candidates, key=lambda r: -r[0]):
        if any(
            np.linalg.norm(outline.mean(0) - p.mean(0))
            < 0.5 * max(np.ptp(outline[:, 0]), np.ptp(p[:, 0]))
            for p in seen
        ):
            continue
        seen.append(outline)

        def bounded(points):
            return np.clip(points + 0.5, 0, gray.shape[::-1])

        case = bounded(outline)
        parts = [("tv", case), ("display", bounded(screen))]
        pedestal = support(gray, case)
        if pedestal is not None:
            parts.append(("monitor_stand", pedestal))
        yield float(score), parts
