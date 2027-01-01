"""Compare edge layout on either side of a proposed head and body."""

import json
from functools import lru_cache

import cv2
import numpy as np

from . import outline_shape
from .profile_shape import HERE


@lru_cache(None)
def axes(n):
    return np.meshgrid(
        np.arange(-5 * n, 5 * n + 1, dtype="f") / n,
        np.arange(-3 * n, 9 * n + 1, dtype="f") / n,
    )


def unit(g, x, y, d, n=8):
    x, y, d = map(float, (x, y, d))
    u, v = axes(n)
    return cv2.remap(
        g,
        (x + d * u).astype("f"),
        (y + d * v).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")


def directional(a, step=4):
    # Edge field at mirrored positions. Keep sign symmetry, gaps and repeated lines.
    h = cv2.GaussianBlur(a, (5, 5), 0.85)
    y, x = np.gradient(h)
    m = np.hypot(x, y)
    t = 1 / (m + cv2.GaussianBlur(m, (13, 13), 3) + 2)
    u = x * t
    v = y * t
    s = m * t
    field = np.stack([u, v, s, u * u - v * v, 2 * u * v, np.abs(u), np.abs(v)], axis=-1)
    center = field.shape[1] // 2
    left = field[:, : center + 1]
    right = field[:, center:][:, ::-1] * np.array([-1, 1, 1, 1, -1, 1, 1], "f")
    mirror = np.concatenate([left + right, abs(left - right), left * right], axis=-1)
    f = cv2.GaussianBlur(mirror, (7, 7), 1.6)
    return f[6:81:step, 12:41:step].ravel()


def haar(a):
    # compare scale-normalized horizontal, vertical strip contrasts
    values = []
    for half, r, h in [(1, 3, 7), (2, 5, 11), (4, 9, 19), (7, 15, 29)]:
        low = cv2.blur(a, (half * 2 + 1, half * 2 + 1))
        sq = cv2.blur(a * a, (h, h))
        mean = cv2.blur(a, (h, h))
        sig = np.sqrt(np.maximum(0, sq - mean * mean) + 36)
        extended = cv2.copyMakeBorder(low, r, r, r, r, cv2.BORDER_REPLICATE)
        up = extended[: -2 * r, r:-r]
        down = extended[2 * r :, r:-r]
        left = extended[r:-r, : -2 * r]
        right = extended[r:-r, 2 * r :]
        z = np.stack(
            [
                (low - mean) / sig,
                (2 * low - up - down) / sig,
                (2 * low - left - right) / sig,
                (left - right) / sig,
                (up - down) / sig,
            ],
            axis=2,
        ).clip(-4, 4)
        u = z[:, :41]
        v = z[:, 40:][:, ::-1] * np.array([1, 1, 1, -1, 1], "f")
        m = np.concatenate([u + v, np.abs(u - v)], axis=-1)
        values.append(cv2.GaussianBlur(m, (5, 5), 1.15)[10:64:4, 16:41:4].ravel())
    return np.concatenate(values)


def expand(g, x, y, d, initial):
    patch = unit(g, x, y, d)
    return np.concatenate([initial, directional(patch), haar(patch)])


def features(gray, pose):
    return expand(gray, *pose[2:5], outline_shape.features(gray, pose))


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "flank_votes.json").read_bytes())
    center, scale, weights = np.asarray(data["linear"], float) / data["units"]
    index, threshold, vote = np.asarray(data["checks"]).T
    return (
        center,
        scale,
        weights,
        index,
        threshold / data["units"],
        vote / data["units"],
    )


def evaluate(data):
    center, scale, weights, index, threshold, vote = parameters()
    linear = np.clip((data - center) / scale, -4, 4) @ weights
    comparisons = np.where(data[..., index] > threshold, vote, -vote).sum(-1)
    return linear + comparisons


def score(gray, pose, *, minimum=None):
    """Only pay for a wider neighborhood if the first comparison is plausible."""
    base = outline_shape.features(gray, pose)
    first = float(sum(outline_shape.evaluate(base)))
    if minimum is not None and first < minimum:
        return
    second = float(evaluate(expand(gray, *pose[2:5], base)))
    return first, second


def resample(gray, head):
    """Measure a head from existing geometry at its own resolution."""
    from . import profile_shape as profile

    x, y = (head.min(0) + head.max(0)) / 2
    d = float(np.ptp(head[:, 0]) / 1.02)
    if d < 4 or d > min(gray.shape) * 0.75:
        return
    cells, _ = next(profile.pyramid(gray, [d]))
    u, v = np.rint((np.array([x, y]) + 0.5) * profile.STEPS / d - 0.25).astype(int)
    v = min(max(0, v), cells.shape[0] - profile.GRID)
    u = min(max(0, u), cells.shape[1] - profile.GRID)
    patch = cells[v : v + profile.GRID, u : u + profile.GRID]
    a, b = profile.tables()
    raw = float((patch * (b + 0.35 * a)).sum())
    pose, _ = outline_shape.pose_at(
        gray, (raw, float(x), float(y), d, patch), screen=False
    )
    return score(gray, pose)


def rejected(gray, items):
    """Look for a strong contradiction at the scale of an existing head.

    Nearby faces can contaminate the patch. Preserve a close group even
    when one person's surrounding context looks wrong in isolation.
    """
    scale = items.size / gray.shape[1::-1]
    heads = {
        r["parent"]: np.asarray(q) / scale
        for r, q, _ in items.rows
        if r.get("role") == "person_head" and "parent" in r
    }
    from .fellow_shape import inconsistent

    for owner, head in heads.items():
        if items.rows[owner][0].get("role") != "person":
            continue
        center = (head.min(0) + head.max(0)) / 2
        width = np.ptp(head[:, 0])
        if any(
            j != owner and np.linalg.norm(q.mean(0) - center) < 1.5 * width
            for j, q in heads.items()
        ):
            continue
        votes = resample(gray, head)
        if votes:
            value = 0.5 * sum(votes)
            if value < -2.55 or (value < -1.7 and inconsistent(gray, head)):
                yield owner


def on_vessel(rows, anchor):
    """A closed cup or bowl can also suggest a crown over a body."""
    center = tuple(map(float, anchor.mean(0)))
    width = np.ptp(anchor[:, 0])
    return any(
        p.get("role") in ("cup", "bowl", "wine_glass")
        and 0.6 * width <= np.ptp(q[:, 0]) <= 1.65 * width
        and cv2.pointPolygonTest(np.asarray(q, "f"), center, False) >= 0
        for p, q, _ in rows
    )


def propose(gray, peaks, items):
    """Recheck uncertain crowns using the shoulders and both body flanks."""
    from .fellow_shape import upright
    from .object_shapes import duplicate_person
    from .profile_shape import fit_body, tables

    a, b = tables()
    weights = b + 0.35 * a
    scale = items.size / gray.shape[1::-1]
    isolated = not any(r.get("role") == "person_head" for r, _, _ in items.rows)
    for raw, x, y, d, patch in peaks:
        x, y, d = map(float, (x, y, d))
        room = (len(gray) - y) / d
        if (
            not 1.4 < room < 13
            or y <= 0.4 * d
            or (weights[7:] * patch[7:]).sum() <= 0.78
        ):
            continue
        anchor = (
            np.array([[x - 0.51 * d, y - 0.61 * d], [x + 0.51 * d, y + 0.61 * d]])
            * scale
        )
        if duplicate_person(items.rows, anchor) or on_vessel(items.rows, anchor):
            continue
        pose, shapes = outline_shape.pose_at(gray, (raw, x, y, d, patch), screen=False)
        small, up, big, _, other = pose[11:16]
        if up - other <= 0.05 or min(small, big) <= 2.75:
            continue
        evidence = score(gray, pose, minimum=-0.6)
        if not evidence:
            continue
        value = 0.5 * sum(evidence)
        cropped = room < 4.35
        extra = {}
        if value < (1.65 if cropped else 2.2):
            extra = upright(gray, x, y, d, value) if isolated else None
            if not extra:
                continue
        # Keep supported standing poses intact and the crown at its measured
        # scale. Retest the torso with wider shoulders if the legs were hidden.
        if not cropped and not pose[-2] and not extra:
            wide = fit_body(gray, x, y, d * 1.12)[0]
            shapes = [wide[0], shapes[1], *wide[2:]]
        yield (
            value,
            [(role, q / gray.shape[1::-1]) for role, q in shapes],
            {
                **extra,
                "local_vote": round(evidence[0], 4),
                "bilateral_vote": round(evidence[1], 4),
            },
        )


def reconsider(gray, items, peaks):
    from .distant_shape import append
    from .object_shapes import FLANK_RULE, layer

    remove = set(rejected(gray, items))
    # Evaluate new peaks against the original claims so a rejected
    # measurement cannot return under a new rule in the same pass.
    estimates = list(propose(gray, peaks, items))
    if remove:
        items.rows = layer(items.rows, remove)
    return len(remove) + append(items, estimates, rule=FLANK_RULE)
