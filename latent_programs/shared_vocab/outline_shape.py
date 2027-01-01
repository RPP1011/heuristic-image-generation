"""Test head candidates against the surrounding shoulders, torso and background.

All measurements are relative to a head diameter. The votes use one shared
directional grid and a small table of one-dimensional comparisons. No
per-photo information or reference shapes are loaded by this search.
"""

import json
from functools import lru_cache

import cv2
import numpy as np

from .group_shape import rim_strength
from .profile_shape import HERE, align, directional_fit, field, fit_body, tables
from .relative_shape import votes


def describe(g, x, y, d):
    """Compare the central profile with the background on both sides."""
    u, v = np.meshgrid(
        np.arange(-40, 41, dtype="f") / 10, np.arange(-30, 91, dtype="f") / 10
    )
    t = cv2.remap(
        g,
        (float(x) + float(d) * u),
        (float(y) + float(d) * v),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    # Contrast relative to the typical scale of edges in this patch.
    h = cv2.GaussianBlur(t, (5, 5), 1.2)
    dy, dx = np.gradient(h)
    ax, ay = abs(dx), abs(dy)
    tot = ax + ay
    # gradients within crown, under chin, left and right torso

    center = tot[22:64, 26:55].mean() + 2
    sx = dx / (tot + 2)
    sym = sx[:, :40] * sx[:, :40:-1]
    st = dx[:, :40] * dx[:, :40:-1]
    flat = abs(h[:, :40] - h[:, :40:-1])
    out = []
    for lo, hi, l, r in [
        (0, 20, 31, 50),
        (20, 26, 31, 50),
        (26, 35, 33, 48),
        (35, 41, 32, 49),
        (41, 59, 30, 51),
        (57, 82, 30, 51),
        (87, 118, 30, 51),
        (26, 55, 5, 25),
        (26, 55, 56, 76),
    ]:
        tile = h[lo:hi, l:r]
        aa = ax[lo:hi, l:r].mean()
        bb = ay[lo:hi, l:r].mean()
        ed = tot[lo:hi, l:r].mean()
        out.extend(
            [
                tile.std() / center,
                aa / center,
                bb / center,
                (aa + 0.5) / (bb + 0.5),
                ed,
                abs(dx[lo:hi, l:r].mean()) / (0.5 + aa),
                abs(dy[lo:hi, l:r].mean()) / (0.5 + bb),
            ]
        )
    for lo, hi, near in [
        (4, 20, 8),
        (21, 27, 6),
        (27, 35, 6),
        (35, 41, 8),
        (41, 58, 13),
        (58, 80, 13),
        (80, 102, 14),
    ]:
        seg = h[lo:hi]
        mid = seg[:, 37:44].mean(1)
        side1 = mid - seg[:, 40 - 2 * near : 40 - near].mean(1)
        side2 = mid - seg[:, 41 + near : 41 + 2 * near].mean(1)
        fl = np.where(side1 * side2 > 0, np.minimum(abs(side1), abs(side2)), 0)
        aa = ax[lo:hi]
        inner = aa[:, 37:44].mean()
        left = aa[:, 40 - near - 3 : 40].max(1)
        right = aa[:, 41 : 44 + near].max(1)
        val = np.minimum(left, right).mean()
        noise = 0.5 * (aa[:, :17].mean() + aa[:, -17:].mean())
        out.extend(
            [
                fl.mean() / (center + 2),
                fl.mean() / (noise + 2),
                fl.mean() / (2 + abs(side1).mean() + abs(side2).mean()),
                val / (noise + 1),
                val / (1 + inner),
                val / (1 + center),
                flat[lo:hi, 40 - near :].mean() / center,
                flat[lo:hi, :22].mean() / center,
                -sym[lo:hi, 40 - near :].mean(),
                -st[lo:hi, 40 - near :].mean() / center**2,
            ]
        )
    # correlation of head and shoulders with translated copies (text or wallpaper)
    sub = h[21:49, 26:55]
    sims = cv2.matchTemplate(h[:81], sub, cv2.TM_CCOEFF_NORMED)
    sims[13:30, 16:37] = 0
    out.extend([sims.max(), sims.mean(), (sims > 0.5).mean()])
    core = tot[18:66, 22:59]
    for k in (core, tot[22:47, 27:54], tot[18:66, :], tot):
        whole = k.mean() + 0.5
        out.extend([k.mean(0).std() / whole, k.mean(1).std() / whole, k.std() / whole])
    # orientation and energy continuity outside silhouette
    a = h[20:55].mean(1)
    m = h[20:55, 35:46].mean(1)
    b = h[20:55, :18].mean(1)
    c = h[20:55, -18:].mean(1)
    for f in [a, b, c, (b + c) * 0.5, m]:
        out.extend(
            [
                (f.std() + 3) / (m.std() + 3),
                np.std(m - f) / (m.std() + 3),
                abs(m - f).mean() / center,
            ]
        )
    return np.array(out, "f")


def pose_grid(gray, x, y, d):
    # Outer edges of torso and feet at about four samples per head width
    u, v = np.meshgrid(
        np.arange(-20, 21, dtype="f") * 0.125, np.arange(-12, 57, dtype="f") * 0.125
    )

    a = (float(x) + float(d) * u).astype("f")
    b = (float(y) + float(d) * v).astype("f")
    patch = cv2.remap(gray, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grid = field(patch)
    h, w = gray.shape
    grid[((a < 0) | (a >= w) | (b < 0) | (b >= h))[::2, ::2]] = 0
    # symmetric pooling
    flipped = grid[:, ::-1, :][:, :, [0, 5, 4, 3, 2, 1, 6, 7]]
    flipped[:, :, 6] *= -1
    full = 0.5 * (grid + flipped)
    return cv2.GaussianBlur(full[:, :11], (3, 3), 0.74)[::2, ::2]


def geom(a):
    (
        _,
        raw,
        _,
        y,
        d,
        wa,
        wb,
        crown,
        jaw,
        shoulder,
        rel,
        small,
        up,
        big,
        altrel,
        alt,
        rim,
        sh,
        left,
        right,
        leg,
        _,
        room,
    ) = a.T
    return np.array(
        [
            raw,
            wa,
            wb,
            crown,
            jaw,
            shoulder,
            rel,
            small,
            up,
            big,
            altrel,
            alt,
            sh,
            left,
            right,
            leg,
            (small + big) / 2,
            up - alt,
            np.minimum(small, big),
            np.maximum(small, big),
            np.log(d),
            np.log(room.clip(0.2)),
            np.minimum(3, rim),
            np.minimum(1, y / d),
            np.minimum(8, room),
            np.maximum(0, room - 11),
            np.minimum(1, up - alt),
            abs(small - big),
            np.minimum(altrel, rel),
            np.maximum(0, alt - up),
        ]
    ).T


def features(gray, pose):
    """Geometric support, contrast context and symmetric orientation cells."""
    x, y, d = pose[2:5]
    cells = np.rint(pose_grid(gray, x, y, d) * 256) / 256
    return np.concatenate(
        [geom(np.array(pose)).ravel(), describe(gray, x, y, d), cells.ravel()]
    )


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "outline_votes.json").read_bytes())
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


def evaluate(measurements):
    """Each threshold supplies a signed vote. Clip atypical linear evidence."""
    u, scale, w, index, theta, weights = parameters()
    linear = np.clip((measurements - u) / scale, -4, 4) @ w
    tests = np.where(measurements[..., index] > theta, weights, -weights).sum(-1)
    return linear, tests


def pose_at(gray, peak, *, screen=True):
    """Measure the same raw pose for fitting and for scoring new peaks."""
    raw, x, y, d, cell = peak
    room = (len(gray) - y) / d
    if screen and (not 1.45 < room < 12 or y < 0.48 * d):
        return
    a, b = tables()
    contributions = cell * (b + 0.35 * a)
    top, jaw, shoulder = [
        float(m.sum())
        for m in [contributions[:4], contributions[4:7], contributions[7:]]
    ]
    if screen and (shoulder < 0.65):
        return
    rel = float(votes(gray, x, y, d).sum())
    if screen and (raw + 0.18 * rel < 3.5):
        return
    strengths, aligned = align(gray, x, y, d)
    if screen and (min(strengths[0], strengths[-1]) < 2.65):
        return
    alternate = max(directional_fit(gray, x, y, d, t)[0] for t in range(1, 4))
    if screen and (strengths[1] - alternate < 0.2):
        return
    rim = rim_strength(gray, x, y, d)
    if screen and (rim >= 5):
        return
    shapes, sh, sides, leg, standing = fit_body(gray, x, y, d)
    if screen and (sh <= 0.11):
        return
    pose = [
        0,
        raw,
        x,
        y,
        d,
        float((cell * a).sum()),
        float((cell * b).sum()),
        top,
        jaw,
        shoulder,
        rel,
        *strengths,
        aligned,
        alternate,
        rim,
        sh,
        min(sides),
        max(sides),
        leg,
        standing,
        room,
    ]
    return pose, shapes


def measure(gray, peak):
    result = pose_at(gray, peak)
    if not result:
        return
    pose, shapes = result
    linear, tests = evaluate(features(gray, pose))
    return float(linear), float(tests), pose, shapes


def propose(gray, peaks):
    for peak in peaks:
        result = measure(gray, peak)
        if not result:
            continue
        linear, tests, pose, shapes = result
        x, y, d = pose[2:5]
        room = pose[-1]
        standing = pose[-2]
        value = linear + tests
        cut = 1.7 if room < 4.35 else 2.6
        if value < cut:
            continue
        # The head estimate often underestimates body scale when the feet
        # are hidden. Refit both flanks independently at the next scale.
        if not standing:
            wide = fit_body(gray, x, y, d * 1.18)[0]
            shapes = [wide[0], shapes[1], *wide[2:]]
        yield (
            value,
            [(k, q / gray.shape[1::-1]) for k, q in shapes],
            {
                "context_score": round(linear, 4),
                "comparison_score": round(tests, 4),
                "stance_support": round(float(pose[-3]), 4),
                "scale_votes": np.round(pose[11:14], 4).tolist(),
                "torso_scale": 1 if standing else 1.18,
            },
        )
