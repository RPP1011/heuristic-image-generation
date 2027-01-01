"""Search for a capped narrow neck opening into the shoulders of a dark flask."""

import cv2 as cv
import numpy as np


def stems(g):
    """Sample the sides of a narrow stem and its transverse closure."""
    image = g.astype("f")
    for width in (2, 3, 4, 5, 7, 9):
        if min(g.shape) < width * 6:
            continue
        n = width
        core = (n // 2) | 1

        def bar(h, w=core):
            return cv.boxFilter(image, -1, (w, h), anchor=(w // 2, 0))

        neck = bar(round(1.65 * n))
        cap = np.roll(bar(n), n, axis=0) - neck
        off = round(n * 0.86)
        left = np.roll(neck, off, axis=1) - neck
        right = np.roll(neck, -off, axis=1) - neck
        sides = np.minimum(left, right)
        rise = np.minimum(sides, cap)
        ledge = np.roll(bar(n, 2 * n + 1), -round(2.3 * n), axis=0)
        spread = (left + right) * 0.5 + neck - ledge
        strength = rise + 0.25 * np.minimum(spread, 60)
        valid = (
            (rise >= 24)
            & (spread > 24)
            & (neck < 76)
            & (strength == cv.dilate(strength, np.ones((n + 1, n + 1), "u1")))
        )
        valid[:n] = False
        valid[-round(5 * n) :] = False
        valid[:, : off + 1] = False
        valid[:, -off - 1 :] = False
        y, x = np.where(valid)
        if len(x):
            yield np.column_stack((x, y, np.full_like(x, n)))


def grid(g):
    return np.vstack([np.empty((0, 3)), *stems(g)])


def measure(g, z):
    """Sample beyond each cap in units of the observed neck diameter."""
    if not len(z):
        return np.empty((0, 6))
    x, y, w = z.T
    u, v = np.meshgrid(np.arange(-8, 9) * 0.25, np.arange(-2, 23) * 0.33)
    xx = x[:, None] + w[:, None] * u.ravel()
    yy = y[:, None] + w[:, None] * v.ravel()
    val = (
        cv.remap(
            g,
            xx.astype("f"),
            yy.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(x), *u.shape)
        .astype("f")
    )
    core = val[:, 2:7, 7:10]
    shaft = core.mean(2)
    # A narrow stem has two parallel edges. Each edge must widen at the shoulder.
    flanks = np.stack([val[:, :, 4:6].mean(2), val[:, :, 11:13].mean(2)], 2)
    contrast = flanks[:, 2:7] - shaft[:, :, None]
    edge = contrast.min(1).min(1)
    centre = val[:, 2:17, 7:10].mean(2)

    smooth = centre.std(1)
    body = val[:, 12:18, 5:12]
    bodymean = body.mean((1, 2))

    jump = flanks[:, 5:11] - flanks[:, 8:14]
    joint = jump.min(2).max(1)
    step = 5 + jump.min(2).argmax(1)
    air = val[:, :2, 7:10].mean((1, 2)) - shaft.mean(1)

    border = np.stack([val[:, 11:18, :3].mean(2), val[:, 11:18, -3:].mean(2)], 2)
    external = border.mean(1) - bodymean[:, None]
    use = (air > 18) & (edge > 2) & (smooth < 32) & (joint > 10)
    return np.column_stack([x, y, w, step, external.min(1), external.max(1)])[use]


def lower_flanks(gray, outline):
    """Test continuity of both sides for half a body width above the foot."""
    width = np.ptp(outline[:, 0])
    x = outline[:, 0].mean()
    y = outline[:, 1].max()
    u, v = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-0.6, -0.1, 6))
    patch = cv.remap(
        gray,
        (x + width * u - 0.5).astype("f"),
        (y + width * v - 0.5).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    inside = patch[:, 7:14].mean(1)
    left = patch[:, 2:5].mean(1)
    right = patch[:, 16:19].mean(1)
    return float((np.minimum(left, right) - inside).mean())


def inspect(g, z):
    """Confirm parallel bilateral walls after the neck expands."""
    x, y, w, step, weak, strong = z.T
    u, v = np.meshgrid(np.arange(-8, 9) * 0.25, np.arange(-2, 24) * 0.5)
    xx = x[:, None] + w[:, None] * u.ravel()
    yy = y[:, None] + w[:, None] * v.ravel()
    a = (
        cv.remap(
            g,
            xx.astype("f"),
            yy.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(x), *u.shape)
        .astype("f")
    )
    left = a[:, :, :9][:, :, ::-1]
    right = a[:, :, 8:]
    q = np.stack([left, right], -1)
    delta = q[:, :, 2:] - q[:, :, :-2]

    def stable(data):
        d = np.clip(data, -45, 45).mean(1)
        return d.max(1), d.argmax(1) + 1

    stem, top = stable(delta[:, 2:6, :3])
    body, bottom = stable(delta[:, 9:16, 3:7])
    bottom += 3
    widen = bottom - top

    def ridge(lo, hi):
        z = a[:, lo:hi]
        return z.mean(1)[:, 5:12].std(1)

    # Seek a dark-to-light transverse boundary under the full foot.
    foot = a[:, 13:, :][:, :, 5:12]
    tip = foot[:, 2:] - foot[:, :-2]
    heel = tip.mean(2) - tip.std(2) * 0.6
    s = heel.argmax(1)

    margin = a[:, 2:6, 7:10]
    n = margin.mean((1, 2))
    cap = margin.std((1, 2))
    panel = a[:, 8:13, 5:12]
    darkest = panel.mean((1, 2))
    upright = a[:, 8:17, 4:13]
    var = abs(np.diff(upright, axis=1)).mean((1, 2))
    spread = np.minimum(q[:, 3:6, 3:5].mean((1, 2)) - q[:, 9:13, 3:5].mean((1, 2)), 140)

    # Look for a strong horizontal return below a dark heel and prevent
    # a printed panel edge from truncating the inferred body.
    index = np.arange(len(s))
    height = 6 + 0.5 * s
    sole = a[index, s + 15, 5:12].mean(1)
    heelshade = a[index, s + 13, 5:12].mean(1)
    bright = (
        (stem.min(1) > 38)
        & (body.min(1) > 25)
        & (widen.min(1) >= 2)
        & (spread.min(1) > 28)
        & (var < 20)
        & (heel.max(1) > 68)
        & (cap < 18)
        & (ridge(8, 14) < 16)
        & (s >= 4)
        & (sole > 140)
        & (heelshade < 60)
        & (y + height * w < len(g))
    )
    # A dark vessel on a dark ledge can lack a clean foot. Require its
    # core to remain uninterrupted and the body flanks to stay distinct.
    dark = (
        (stem.min(1) > 16)
        & (body.min(1) > 7)
        & (widen.min(1) >= 2)
        & (cap < 6)
        & (var < 6)
        & (n < 18)
        & (darkest < 18)
        & (spread.min(1) > 21)
        & (step >= 6)
        & (strong > 15)
        & (weak > 9)
        & (w >= 3)
        & (a[:, 10:24, 6:11].mean(2).std(1) < 6)
        & (y + 7 * w < len(g))
    )
    for i in np.flatnonzero(bright | dark):
        height0 = height[i] if bright[i] else 7.3
        span = np.clip(bottom[i].sum() * 0.25, 2.1, 3.6)
        # The neck joins a wider body. Preserve its own editable outline.
        neck = np.clip((step[i] - 1) * 0.33, 1.3, 3)
        x0 = x[i] + 0.5
        y0 = y[i] - 0.18 * w[i]
        width = w[i] * span * 0.5
        end = y0 + height0 * w[i]
        a0 = y0 + neck * w[i]
        b0 = a0 + 0.95 * w[i]
        offsets = np.array([0.55 * w[i], 0.5 * w[i], width, width, 0.87 * width])
        levels = np.array([y0, a0, b0, end - 0.3 * w[i], end])
        left = np.column_stack((x0 - offsets, levels))
        right = np.column_stack((x0 + offsets, levels))

        def shell(count, L=left, R=right):
            return np.clip(
                np.vstack((L[:count], R[:count][::-1])) / g.shape[::-1], 0, 1
            )

        parts = [("bottle", shell(5)), ("bottle_neck", shell(2))]
        # A limb may have a sharp transition at the ground but lose
        # the flared body's bilateral contrast just before that edge.
        if bright[i] and lower_flanks(g, parts[0][1] * g.shape[::-1]) < 25:
            continue
        label = (
            "bounded dark flask with visible heel"
            if bright[i]
            else "dark flask with flared shoulders and persistent body"
        )
        yield (
            float(stem[i].min() + body[i].min()),
            parts,
            label,
            {"neck_width": float(w[i])},
        )


def detect(gray, image=None):
    if min(gray.shape) < 20:
        return []
    if max(gray.shape) > 160:
        s = 160 / max(gray.shape)
        gray = cv.resize(
            gray,
            (max(1, round(s * gray.shape[1])), max(1, round(s * gray.shape[0]))),
            interpolation=cv.INTER_AREA,
        )
    candidates = grid(gray)
    found = []
    # Bound the strip allocations for dense repeated textures.
    for start in range(0, len(candidates), 128):
        z = measure(gray, candidates[start : start + 128])
        if len(z):
            found.extend(inspect(gray, z))
    kept = []
    for row in sorted(found, key=lambda a: -a[0]):
        q = row[1][1][1]
        if any(
            np.linalg.norm(q.mean(0) - prev[1][1][1].mean(0)) < np.ptp(q[:, 0]) * 1.5
            for prev in kept
        ):
            continue
        kept.append(row)
    return kept
