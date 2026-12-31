"""Sparse, motion-compensated tracking with a changing foreground reliability mask."""

import cv2
import numpy as np

from .tracker import DATES, design, project, sample, trace

XY = np.indices((128, 128), dtype="f").transpose(1, 2, 0)[..., ::-1].copy()
XX = design(XY.reshape(-1, 2))


def residual(a, b, beta):
    p = XY + (XX @ beta).reshape(128, 128, 2).astype("f")
    err = np.abs(
        a - cv2.remap(b, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ).mean(2)
    return cv2.GaussianBlur(np.clip((err - 4) / 28, 0, 1), (5, 5), 0.85)


def advance(a, b, p, velocity, beta, dt):
    h = 3
    q = p.round().clip(0, 127).astype(int)
    template = cv2.copyMakeBorder(a, h, h, h, h, cv2.BORDER_REPLICATE)
    cam = design(p.clip(0, 127)) @ beta
    pred = p + cam + velocity * dt
    r = 10 if dt == 1 else 15
    g = r + h
    window = cv2.copyMakeBorder(b, g, g, g, g, cv2.BORDER_REPLICATE)
    center = pred.round().clip(0, 127).astype(int)
    costs = []
    for (x, y), (u, v) in zip(q, center, strict=True):
        src = template[y : y + 2 * h + 1, x : x + 2 * h + 1]
        dst = window[v : v + 2 * g + 1, u : u + 2 * g + 1]
        costs.append(cv2.matchTemplate(dst, src, cv2.TM_SQDIFF))
    costs = np.array(costs).reshape(len(p), -1) / ((2 * h + 1) ** 2 * 3)
    dx = np.stack(np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1)), -1).reshape(
        -1, 2
    )
    pts = center[:, None] + dx
    reg = np.sum((pts - pred[:, None]) ** 2, axis=2)
    penalty = 0.45 * np.log1p(reg / (16 * dt))
    score = np.log1p(costs / 110) + penalty
    ids = score.argmin(1)
    row = np.arange(len(p))
    result = pts[row, ids] + (p - p.round())
    residual_move = result - p - cam
    vel = velocity * 0.25 + 0.75 * residual_move / dt
    return result, vel, costs[row, ids], cam


def moving(frames, pos, dates):
    prev = frames[3]
    prev_f = cv2.GaussianBlur(prev.astype("f"), (3, 3), 0.6)
    offsets = np.array([[0, 0], [0, 3], [0, -3], [3, 0], [-3, 0]])
    p = (pos[:, None] + offsets).reshape(-1, 2)
    vel = np.zeros_like(p)
    last = 3
    evidence = []
    for t in sorted(i for i in frames if i > 3):
        im = frames[t]
        beta = project(*[cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (prev, im)])
        b = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.6)
        q, vel, _cost, cam = advance(prev_f, b, p, vel, beta, t - last)
        # Smooth velocity within a local cloud of independently tracked points.
        # Preserve offsets when a majority of the cloud moves together.
        changes = (q - p).reshape(-1, len(offsets), 2)
        center = np.median(changes, 1, keepdims=True)
        slip = changes - center
        small = np.linalg.norm(slip, axis=2, keepdims=True) < 3.0
        move = (changes - 0.36 * slip * small).reshape(-1, 2)
        q = p + move
        vel -= 0.36 * (slip * small).reshape(-1, 2) / (t - last)
        if t <= 6:
            change = sample(residual(prev_f, b, beta).astype("f"), p)
            speed = np.linalg.norm(q - p - cam, axis=1)
            evidence.append(change * np.minimum(speed / 2, 1))
        if t in dates:
            predictions = q.reshape(-1, len(offsets), 2) - offsets
            middle = np.median(predictions, 1)
            spread = np.linalg.norm(predictions - middle[:, None], axis=2)
            agree = (spread < 6).sum(1) >= 3
            best = np.where(agree[:, None], middle, predictions[:, 0])
            yield t, best, np.mean(evidence, 0).reshape(-1, len(offsets)).mean(1)
        p = q
        prev = im
        prev_f = b
        last = t


def difference(a, b, src, dst):
    offsets = np.array([(x, y) for x in [-2, 0, 2] for y in [-2, 0, 2]])

    def f(im, p):
        return sample(
            cv2.GaussianBlur(im.astype("f"), (3, 3), 0.85), p[:, None] + offsets
        )

    return np.mean(abs(f(a, src) - f(b, dst)), axis=(1, 2))


def initial(frames, pos):
    # Evidence on both sides of the initial click. A fast foreground track
    # should not be explained by stationary surface flow in either direction.
    src = frames[3]
    score = []
    for t in (1, 2, 4, 5):
        target = frames[t]
        beta = project(*[cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (src, target)])
        score.append(difference(src, target, pos, pos + design(pos) @ beta))
    return np.min(score, axis=0)


def recover(frames, pos, dates=DATES):
    init = initial(frames, pos)
    for (t, r), (u, m, ev) in zip(
        trace(frames, pos, dates), moving(frames, pos, dates), strict=True
    ):
        assert t == u
        a = difference(frames[3], frames[t], pos, r["bound"])
        b = difference(frames[3], frames[t], pos, m)
        gate = (ev > 0.18) & (init > 9) & (a + 6 > b * 0.76)
        combined = (ev > 0.12) & (init > 8) & (a + 12 > b * 0.65)
        prefer = (ev > 0.28) & (init > 5) & (a > b * 0.9 + 2)
        yield (
            t,
            {
                **r,
                "sparse": m,
                "initial": np.where((init > 12)[:, None], m, r["bound"]),
                "select": np.where(gate[:, None], m, r["bound"]),
                "combined": np.where(combined[:, None], m, r["bound"]),
                "strict": np.where(prefer[:, None], m, r["bound"]),
            },
        )


def interpolate(frames, pos):
    assert all(t not in frames for t in DATES)
    obs = dict(recover(frames, pos, (9, 10, 12, 15, 16, 18, 21, 22)))
    for t in DATES:
        prev, now = obs[t - 2], obs[t - 1]
        out = {k: 2 * now[k] - prev[k] for k in now}
        if t + 1 in obs:
            for k in ("select", "combined", "initial", "strict", "bound", "sparse"):
                out["inter_" + k] = 0.5 * (now[k] + obs[t + 1][k])
        else:
            for k in ("select", "combined", "initial", "strict", "bound", "sparse"):
                out["inter_" + k] = out[k]
        yield t, out
