"""Robust motion votes from a local constellation and bidirectional background checks."""

import cv2
import numpy as np

from .drift import difference
from .tracker import DATES, design, project, sample, trace


def camera(a, b):
    return project(
        cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    )


def support(frames, p):
    # Allow registration uncertainty of a pixel on either side. Persistent
    # texture near the resting location in several views favors a static point.
    source = frames[3]
    distances = []
    for t in (0, 1, 2, 4, 5, 6, 7):
        target = frames[t]
        predicted = p + design(p) @ camera(source, target)
        err = np.minimum.reduce(
            [
                difference(source, target, p, predicted + delta)
                for delta in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
            ]
        )
        distances.append(err)
    return np.sort(np.array(distances), axis=0)


def search(a, b, p, pred, dt, h=3):
    # RGB template search initialized by a velocity prior. Peak location
    # is refined in both axes with a quadratic around the discrete optimum.
    rad = 12 if dt == 1 else 17
    size = 2 * rad + 1
    g = h + rad
    source = cv2.copyMakeBorder(a, h, h, h, h, cv2.BORDER_REPLICATE)
    dest = cv2.copyMakeBorder(b, g, g, g, g, cv2.BORDER_REPLICATE)
    start = p.round().clip(0, 127).astype(int)
    center = pred.round().clip(0, 127).astype(int)
    err = []
    for (x, y), (u, v) in zip(start, center, strict=True):
        win = dest[v : v + 2 * g + 1, u : u + 2 * g + 1]
        part = source[y : y + 2 * h + 1, x : x + 2 * h + 1]
        err.append(cv2.matchTemplate(win, part, cv2.TM_SQDIFF))
    err = np.array(err) / ((2 * h + 1) ** 2 * 3)
    step = np.arange(-rad, rad + 1, dtype="f")
    x, y = np.meshgrid(step, step)
    d = pred - center
    penalty = (x - d[:, None, None, 0]) ** 2 + (y - d[:, None, None, 1]) ** 2
    val = np.log1p(err / 85) + 0.3 * np.log1p(penalty / (18 * dt))
    i = np.arange(len(p))
    v, u = np.divmod(val.reshape(len(p), -1).argmin(1), size)
    best = val[i, v, u]

    def refine(a, b):
        return np.clip(0.5 * (a - b) / np.maximum(0.1, a + b - 2 * best), -0.45, 0.45)

    du = refine(val[i, v, np.maximum(0, u - 1)], val[i, v, np.minimum(size - 1, u + 1)])
    dv = refine(val[i, np.maximum(0, v - 1), u], val[i, np.minimum(size - 1, v + 1), u])
    move = center - start + np.stack([u + du, v + dv], 1) - rad
    return move, best


def expedition(frames, pos, dates, active):
    # Include synthetic neighbors around every selected query. No other
    # foreground clicks or simulator membership enter this local estimate.
    offsets = np.array(
        [[0, 0], [0, 3], [0, -3], [3, 0], [-3, 0], [3, 3], [-3, -3], [-3, 3], [3, -3]]
    )
    m = len(offsets)
    p = (pos[active, None] + offsets).reshape(-1, 2)
    vel = np.zeros_like(p)
    previous = 3
    a = cv2.GaussianBlur(frames[3].astype("f"), (3, 3), 0.55)
    pix = sample(a, p).reshape(-1, m, 3)
    weights = 0.3 + 0.7 * np.exp(-abs(pix - pix[:, :1]).mean(2) / 32)
    weights[:, 0] = 2.8
    travel = []
    for t in sorted(k for k in frames if k > 3):
        if not len(p):
            if t in dates:
                yield t, pos.copy(), np.zeros(len(pos))
            continue
        dt = t - previous
        b = cv2.GaussianBlur(frames[t].astype("f"), (3, 3), 0.55)
        beta = camera(frames[previous], frames[t])
        global_flow = design(p.clip(0, 127)) @ beta
        prediction = p + global_flow + vel * dt
        shift, cost = search(a, b, p, prediction, dt)
        shifts = shift.reshape(-1, m, 2)
        # Seek a shared translation mode without forcing local rigidity.
        near = np.sum((shifts[:, :, None] - shifts[:, None]) ** 2, 3)
        w = weights * np.exp(-0.4 * cost.reshape(-1, m))
        votes = (np.exp(-near / (6 * dt)) * w[:, None]).sum(2)
        best = votes.argmax(1)
        mode = shifts[np.arange(len(best)), best]
        resid = shifts - mode[:, None]
        length = np.linalg.norm(resid, axis=2)
        small = np.minimum(1, 2.2 / np.maximum(length, 0.01))
        conf = np.minimum(1, votes.max(1) / 2.8)
        alpha = conf[:, None] * (1 - 0.6 * small)
        move = (shifts - resid * alpha[:, :, None]).reshape(-1, 2)
        vel = 0.22 * vel + 0.78 * (move - global_flow) / dt
        p = p + move
        if t <= 6:
            travel.append(np.linalg.norm(vel.reshape(-1, m, 2).mean(1), axis=1))
        if t in dates:
            centers = p.reshape(-1, m, 2) - offsets
            src = centers[:, 0]
            delta = centers - src[:, None]
            w = weights / (1 + np.sum(delta**2, 2) / 16)
            dest = pos.copy()
            dest[active] = src + (delta * w[:, :, None]).sum(1) / w.sum(1)[:, None]
            speed = np.zeros(len(pos))
            speed[active] = np.median(travel, 0)
            yield t, dest, speed
        a = b
        previous = t


def recover(frames, pos, dates=DATES):
    evidence = support(frames, pos)
    active = evidence[2] > 3
    for (t, values), (other, proposal, speed) in zip(
        trace(frames, pos, dates), expedition(frames, pos, dates, active), strict=True
    ):
        assert t == other
        src = frames[3]
        still = values["bound"]
        baseline = difference(src, frames[t], pos, still)
        motion = difference(src, frames[t], pos, proposal)
        travel = (speed > 1.15) & (evidence[2] > 6)
        reliable = (evidence[1] > 8) & (speed > 1.6)
        mask = travel & (reliable | (motion < 1.3 * baseline + 6))
        yield (
            t,
            {
                **values,
                "sparse": proposal,
                "travel": np.where(travel[:, None], proposal, still),
                "combined": np.where(mask[:, None], proposal, still),
            },
        )


def interpolate(frames, pos):
    assert all(t not in frames for t in DATES)
    obs = dict(recover(frames, pos, (9, 10, 12, 15, 16, 18, 21, 22)))
    for t in DATES:
        a, b = obs[t - 2], obs[t - 1]
        out = {k: 2 * b[k] - a[k] for k in b}
        for k in ("combined", "travel"):
            out["inter_" + k] = 0.5 * (b[k] + obs[t + 1][k]) if t + 1 in obs else out[k]
        yield t, out
