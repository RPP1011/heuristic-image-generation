"""Development only. Compensate local parallax with paths from the click."""

import cv2
import numpy as np

from .consensus import camera, expedition, support
from .drift import difference
from .tracker import DATES, candidates, design, flow, sample


def recover(frames, pos, dates=DATES):
    # Estimate a persistent motion residual in screen coordinates. Candidate
    # displacements scale with elapsed time, not with a known camera.
    axes = np.array([-1.5, -0.9, -0.5, -0.25, 0, 0.25, 0.5, 0.9, 1.5])
    directions = np.array([(x, y) for x in axes for y in axes if x * x + y * y <= 2.26])
    n = len(pos)
    offsets = np.array([(x, y) for x in (-3, 0, 3) for y in (-3, 0, 3)])

    def read(im, points):
        smooth = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.7)
        v = (points[..., None, :] + offsets).reshape(-1, 2)
        return np.concatenate(
            [sample(smooth, x) for x in np.array_split(v, 1 + len(v) // 25000)]
        ).reshape(*points.shape[:-1], 9, 3)

    evidence = support(frames, pos)
    active = evidence[2] > 3
    mover = iter(expedition(frames, pos, dates, active))
    origin = frames[3]
    initial = read(origin, pos)[:, None]
    base = pos.copy()
    chain = pos.copy()
    costs = []
    last = 3
    for t in sorted(i for i in frames if i > 3):
        im = frames[t]
        delta = camera(frames[last], im)
        base = base + design(base.clip(-10, 137)) @ delta
        mono = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        chain = chain + sample(flow(mono(frames[last]), mono(im)), chain)
        steps = t - 3
        targets = base[:, None] + steps * directions
        profile = abs(read(im, targets) - initial).mean((2, 3))
        costs.append(np.log1p(profile / 9))
        if t in dates:
            s, proposal, speed = next(mover)
            assert s == t
            # A single moving blocker can dominate a few frames. Trim them.
            trim = np.sort(np.stack(costs), axis=0)[
                : max(1, int(len(costs) * 0.66))
            ].mean(0)
            score = trim + 0.36 * costs[-1] + 0.16 * np.sum(directions**2, axis=1)
            idx = np.argmin(score, axis=1)
            prior = targets[np.arange(n), idx]
            static = candidates(origin, im, pos, prior, chain)
            a = difference(origin, im, pos, static)
            b = difference(origin, im, pos, proposal)
            resting = trim[np.arange(n), idx]
            trust = (speed > 1) & (evidence[2] > 5) & (resting > 0.56)
            dynamic = trust & ((b < 1.25 * a + 8) | ((evidence[1] > 8) & (speed > 1.5)))
            yield (
                t,
                {
                    "fixed": pos,
                    "camera": base,
                    "chain": chain,
                    "bound": static,
                    "sparse": proposal,
                    "combined": np.where(dynamic[:, None], proposal, static),
                },
            )
        last = t


def interpolate(frames, pos):
    assert all(t not in frames for t in DATES)
    obs = dict(recover(frames, pos, (9, 10, 12, 15, 16, 18, 21, 22)))
    for t in DATES:
        a, b = obs[t - 2], obs[t - 1]
        out = {k: 2 * b[k] - a[k] for k in b}
        out["inter_combined"] = (
            0.5 * (b["combined"] + obs[t + 1]["combined"])
            if t + 1 in obs
            else out["combined"]
        )
        yield t, out
