"""Cross-check a whole standing silhouette against an independent local head vote."""

import json
from functools import lru_cache

import cv2
import numpy as np

from . import profile_shape
from .group_shape import directions, rim_strength
from .relative_shape import votes
from .traffic_votes import scan


@lru_cache(maxsize=1)
def weights():
    record = json.loads((profile_shape.HERE / "pedestrian_votes.json").read_bytes())
    return np.asarray(record["votes"], "f") / record["units"]


def locate(gray, x, y, height):
    """Refit only the head, allowing lateral movement relative to the feet."""
    d = height / 7.1
    u, v = np.meshgrid(np.arange(-23, 24) / 10, np.arange(-22, 25) / 10)
    center = y - height + 0.64 * d
    patch = cv2.remap(
        gray,
        (x + d * u).astype("f"),
        (center + d * v).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    a, b = profile_shape.tables()
    m = cv2.matchTemplate(profile_shape.field(patch), b + 0.35 * a, cv2.TM_CCORR)
    j, k = np.unravel_index(m.argmax(), m.shape)
    return (
        float(m[j, k]),
        x + d * (2 * (k + 6) - 23) / 10,
        center + d * (2 * (j + 4) - 22) / 10,
        d,
    )


def section(gray, x, y, d, top, bottom, width):
    dy, dx = np.mgrid[top:bottom, -width : width + 1] * 0.1
    return cv2.remap(
        gray,
        (x + dx * d).astype("f"),
        (y + dy * d).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")


def flanks(gray, x, y, d):
    """Sustained opposite edges down the torso, continuing below the waist."""
    a = section(gray, x, y, d, -20, 84, 28)
    edge = a[:, 4:] - a[:, :-4]
    left, right = edge[:, 9:23], edge[:, 30:44]
    both = np.maximum(
        np.minimum(left.max(1), -right.min(1)), np.minimum(-left.min(1), right.max(1))
    )
    outside = 0.5 * (abs(edge[:, :8]).mean(1) + abs(edge[:, -8:]).mean(1))
    noise = outside[22:75].mean()
    axis = abs(edge[27:76, 10:42]).mean() / (
        1 + abs(a[29:78, 12:44] - a[25:74, 12:44]).mean()
    )
    if axis <= 0.86 or both[48:73].mean() <= 0.80 * (5 + noise):
        return
    return float(both[27:75].mean() / (5 + noise))


def separation(gray, x, y, d):
    """Reject repeated stripes and objects whose centerline continues into the ground."""
    a = section(gray, x, y, d, -12, 102, 35)
    center = a[:, 32:39].mean(1)
    left = center - a[:, 8:18].mean(1)
    right = center - a[:, 53:63].mean(1)
    value = np.where(left * right > 0, np.minimum(abs(left), abs(right)), 0.0)
    joint = np.maximum(abs(left), abs(right))
    edge = abs(a[:, 6:] - a[:, :-6])
    ripple = np.minimum(edge[14:64, :15].mean(1), edge[14:64, -15:].mean(1)).mean()
    contrast = value[17:51].mean() + value[51:74].mean()
    change = contrast / (2 * value[85:].mean() + 10)
    isolation = contrast / (2 * ripple + 10)
    cap = value[9:16].mean() / (value[:6].mean() + 5)
    if (
        value[26:56].mean() <= 0.30 * (joint[21:51].mean() + 5)
        or cap <= 0.5
        or isolation <= 1.15
        or change <= 1.2
    ):
        return
    a = section(gray, x, y, d, -12, 107, 43)
    inside = a[:, 40:47].mean(1)
    sides = np.stack([a[:, 8:23].mean(1), a[:, 64:79].mean(1)], 1)
    silhouette = abs(sides - inside[:, None]).min(1)[19:60].mean()
    spread = abs(inside[87:108, None] - sides[87:108]).mean()
    drop = abs(inside[30:61].mean() - inside[87:108].mean())
    flank = abs(sides[20:60].mean() - sides[87:108].mean())
    ground = drop / (flank + 8)
    if ground <= 0.65 or silhouette <= 0.70 * (spread + 10):
        return
    return tuple(map(float, (isolation, change, ground)))


def outline(gray, x, y, d):
    """Find the cessation of paired edges near the feet and fit shoulder extent."""
    a = section(gray, x, y, d, -14, 96, 30)
    center = a[:, 28:33].mean(1)
    flank = (a[:, :9].mean(1) + a[:, -9:].mean(1)) * 0.5
    grad = abs(a[:, 6:] - a[:, :-6])
    edge = np.minimum(grad[:, 11:24].max(1), grad[:, 31:44].max(1))
    sm = cv2.blur((0.35 * abs(center - flank) + 0.65 * edge)[:, None], (1, 7)).ravel()
    tip = np.arange(61, 95)
    stop = sm[tip - 5] - sm[tip + 5] - 0.032 * abs(tip - 78) * sm[27:64].mean()
    if stop.max() <= 0.1 * (10 + sm[25:65].mean()):
        return
    lower = (tip[stop.argmax()] - 14) * 0.1
    width = grad[22:46].mean(0)
    left = (width[12:21].argmax() - 15) * 0.1
    right = (width[34:43].argmax() + 7) * 0.1
    theta = np.arange(12) * np.pi / 6
    head = np.stack([0.50 * np.sin(theta), -0.61 * np.cos(theta)], 1)
    body = np.array(
        [
            [-0.29, 0.4],
            [left * 0.8, 0.67],
            [left, 1.03],
            [left, 2.25],
            [left * 0.8, lower * 0.49],
            [right * 0.8, lower * 0.49],
            [right, 2.25],
            [right, 1.03],
            [right * 0.8, 0.67],
            [0.29, 0.4],
        ]
    )
    leg = np.array(
        [[0, lower * 0.45], [0.1, lower], [0.65, lower], [0.86, lower * 0.45]]
    )
    return [
        (role, np.clip((shape * d + [x, y]) / gray.shape[1::-1], 0, 1))
        for role, shape in [
            ("person", body),
            ("person_head", head),
            ("leg", leg),
            ("leg", leg * [-1, 1]),
        ]
    ]


def verify(gray, proposal):
    whole, u, v, h = proposal[:4]
    peak, x, y, d = locate(gray, u, v, h)
    if peak <= 3.15:
        return
    up, *others = directions(gray, x, y, d)
    gap = up - max(others)
    relative = float(votes(gray, x, y, d).sum())
    score = whole + 0.25 * (up + peak - 6) + 0.10 * gap + 0.16 * relative
    if score <= 5.23 or gap <= 0.35 or rim_strength(gray, x, y, d) >= 5:
        return
    contrast = flanks(gray, x, y, d)
    if contrast is None:
        return
    ratios = separation(gray, x, y, d)
    if ratios is None:
        return
    quality = score + float(
        np.dot(
            [0.16, 0.23, 0.19, 0.18], np.log(0.3 + np.minimum([*ratios, contrast], 5))
        )
    )
    if quality < 6.4:
        return
    parts = outline(gray, x, y, d)
    if parts:
        return (
            quality,
            parts,
            {
                "standing_vote": round(whole, 5),
                "crown_vote": round(peak, 5),
                "orientation_gap": round(gap, 5),
                "ground_contrast": round(ratios[2], 4),
            },
        )


def peaks_for(gray):
    if min(gray.shape) < 24:
        return []
    return scan(gray, {"person": weights()}, limit=15, minimum=4.35, patch=False)[
        "person"
    ]


def propose(gray, peaks=None):
    if min(gray.shape) < 24:
        return
    if peaks is None:
        peaks = peaks_for(gray)
    for proposal in peaks:
        if proposal[0] >= 4.35:
            result = verify(gray, proposal)
            if result:
                yield result
