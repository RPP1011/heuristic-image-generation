"""An oblique laptop and a microwave each need a distinct second surface.

A screen supports a keyboard plane projected away from the hinge. A microwave
window shares a plane with a narrow control strip, across a vertical rib.
"""

import cv2 as cv
import numpy as np

from . import bezel_shape as bezel
from . import notebook_shape as nb

LAPTOP = "slanted display with a supported deck extending from the hinge"
MICROWAVE = "broad window separated from a narrow control strip"


def candidates(g):
    H, W = g.shape
    smooth = cv.GaussianBlur(g, (3, 3), 0.65)
    seen = []
    for t in range(25, 246, 18):
        for c in cv.findContours(
            cv.threshold(smooth, t, 255, cv.THRESH_BINARY)[1],
            cv.RETR_LIST,
            cv.CHAIN_APPROX_SIMPLE,
        )[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                w < 14
                or h < 10
                or not 0.55 < w / h < 2.5
                or min(x, y, W - x - w, H - y - h) < 1
            ):
                continue
            if abs(cv.contourArea(c)) < 0.43 * w * h:
                continue
            hull = cv.convexHull(c)
            area = cv.contourArea(hull)
            if abs(cv.contourArea(c)) < 0.75 * area:
                continue
            for frac in (0.062, 0.105, 0.15):
                q = cv.approxPolyDP(hull, frac * np.sqrt(area), True)[:, 0]
                if len(q) <= 4:
                    break
            if len(q) != 4 or cv.contourArea(q) < 0.76 * area:
                continue
            q = np.roll(q, -q.sum(1).argmin(), 0)
            a, b, c, d = q
            u, v = (b - a + c - d) * 0.5, (d - a + c - b) * 0.5
            if min(u[0], v[1]) < 8:
                continue
            if (
                max(abs(u[1]), abs(v[0])) < 0.20 * u[0]
                and abs(v[0]) < 0.25 * v[1]
                and 1.42 < u[0] / v[1] < 2.52
                and u[0] > 18
            ):
                k = 0
            elif (
                0.30 * abs(u[0]) < abs(u[1]) < 1.5 * abs(u[0])
                and 0.12 * abs(v[1]) < abs(v[0]) < 0.8 * abs(v[1])
                and u[1] * v[0] < 0
            ):
                k = 1
            else:
                continue
            if any(abs(z - q).max() < 2 for z in seen):
                continue
            seen.append(q)
            yield k, q.astype("f")


def _sample(g, q):
    u, v = np.meshgrid(np.arange(-3, 44) / 40, np.arange(-3, 26) / 22)
    return nb._read(g, nb._surface(q, u[..., None], v[..., None]))


def _controls(a):
    """Compare the left pane to the rightmost strip across a measured rib."""
    f = a[3:-3, 3:-3]
    m = f[5:19]
    x = m[:, 25:34]
    # The rib can be raised or recessed. Require contrast against both sides.
    left = x - m[:, 22:31]
    right = x - m[:, 28:37]
    span = np.maximum(np.minimum(left, right), np.minimum(-left, -right))
    support = span.clip(-28, 28).mean(0)
    k = int(support.argmax()) + 25
    pane = m[:, 6 : k - 5]
    control = m[:, k + 2 : 39]
    flat = float(np.mean(abs(np.diff(pane, axis=1))))
    variation = float(np.mean(abs(np.diff(control, axis=1))))
    cross = float(np.mean(abs(np.diff(pane, axis=0))))
    profile = f[1:-1, 6 : k - 5].mean(1)
    return k, float(support.max()), flat, variation, cross, profile


def _distinct(rib, flat, variation, cross, profile):
    return (
        rib > 5
        and flat < 3
        and variation > max(2.3 * flat, 4)
        and cross > 2
        and np.ptp(profile) > 17
        # A panel that stays luminous even in its darkest rows may be a screen.
        and profile.min() < 180
    )


def _appliance(q, sample):
    split, rib, flat, variation, cross, profile = _controls(sample)
    if not _distinct(rib, flat, variation, cross, profile):
        return
    # The two strongest transitions in opposite halves delimit the glass.
    step = abs(profile[2:] - profile[:-2])
    top, bottom = step[:9].argmax() + 2, step[10:].argmax() + 12

    def region(x, r, t, b):
        return nb._surface(
            q, np.array([[x], [r], [r], [x]]) / 40, np.array([[t], [t], [b], [b]]) / 22
        )

    parts = [("microwave", q)]
    if bottom - top >= 7 and min(step[top - 2], step[bottom - 2]) > 8:
        parts.append(("microwave_window", region(3, split - 2, top, bottom)))
    parts.append(("control_panel", region(split + 1, 39, 2, 20)))
    return (
        rib + variation - flat,
        parts,
        MICROWAVE,
        {
            "separator": round(rib, 2),
            "panel_variation": round(variation, 2),
            "glass_variation": round(flat, 2),
        },
    )


def _support(g, s, t, h):
    """Signed changes across the line, so scattered texture cancels."""
    v = t - s
    n = v[:, ::-1] * [1, -1] / np.linalg.norm(v, axis=1)[:, None]
    pts = (
        np.broadcast_to(s, t.shape)[:, None]
        + np.linspace(0.08, 0.92, 31)[:, None] * v[:, None, :]
    )
    p = (0.04 * h + 0.4) * n[:, None]
    z = nb._read(g, pts + p) - nb._read(g, pts - p)
    return np.abs(np.clip(z / 32, -1, 1).mean(1))


def _hinge(g, q):
    a, b, c, d = q
    u = c - d
    h = np.linalg.norm(d - a + c - b) * 0.5
    sign = np.sign(u[1])
    if not sign or h < 10:
        return
    stroke = np.linalg.norm(u)
    norm = np.array([-u[1], u[0]]) / stroke
    # A projected keyboard extends towards the viewer, opposite the incline.
    l = d + norm * h * 0.09 - u * 0.06
    r = c + norm * h * 0.09 + u * 0.06
    dx, dy = np.mgrid[0.48:1.51:0.055, 0.22:0.92:0.05].reshape(2, -1)
    rays = h * np.column_stack([-sign * dx, dy])
    fronts = l + rays - 0.04 * u
    backs = r + rays + 0.04 * u
    far = _support(g, fronts, backs, h)
    near = np.column_stack([_support(g, l, fronts, h), _support(g, r, backs, h)])
    strength = near.max(1) + 0.3 * near.min(1) + 0.5 * far
    expected = 0.57 + min(0.7, abs(u[1]) / stroke)
    priority = strength - 0.73 * abs(dx - expected) - 0.73 * abs(dy - 0.53)
    j = priority.argmax()
    return float(strength[j]), np.array([l, r, backs[j], fronts[j]]), float(dx[j])


def _laptop(g, q, sample):
    f = sample[3:-3, 3:-3]
    # A luminous display must have a return at each side.
    stops = [
        f[:, 1].mean() - sample[:, 0].mean(),
        f[:, -2].mean() - sample[:, -1].mean(),
        f[1].mean() - sample[0].mean(),
        f[-2].mean() - sample[-1].mean(),
    ]
    if min(stops) <= 20:
        return
    params = bezel.parameters()
    votes = bezel.describe(g, q)
    panel = float(bezel.evaluate(votes, params["panel"]))
    if panel <= 0.15:
        return
    fit = _hinge(g, q)
    if fit is None:
        return
    strength, deck, shift = fit
    if strength < 0.65 or shift < 0.65:
        return
    lid = float(bezel.evaluate(votes, params["lid"]))
    room = float(bezel.evaluate(bezel.context(g), params["desk"]))
    keys = nb._keys(nb._sample(g, deck), deck)
    if not (room > 0.7 and lid > -0.5 or panel > 1 and room > -1 and keys is not None):
        return
    case = q.mean(0) + (q - q.mean(0)) * 1.14
    body = np.vstack([case[:2], deck[1], deck[2], deck[3], deck[0]])
    parts = [("laptop", body), ("display", q)]
    if keys is not None:
        parts.append(("laptop_keyboard", keys))
    return (
        panel + strength,
        parts,
        LAPTOP,
        {
            "panel_vote": round(panel, 2),
            "lid_vote": round(lid, 2),
            "deck_edges": round(strength, 3),
            "desk_vote": round(room, 2),
        },
    )


def detect(gray, image=None):
    """Return normalized proposals in the shared search frame."""
    if min(gray.shape) < 16:
        return []
    results = []
    for tilted, q in candidates(gray):
        sample = _sample(gray, q)
        item = _laptop(gray, q, sample) if tilted else _appliance(q, sample)
        if item is None:
            continue
        score, parts, rule, details = item
        family = [
            (name, np.clip((v + 0.5) / gray.shape[::-1], 0, 1)) for name, v in parts
        ]
        results.append((float(score), family, rule, details))
    return results
