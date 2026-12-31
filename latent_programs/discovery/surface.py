"""Camera-relative motion inferred from RGB trajectories near a queried point."""

import cv2
import numpy as np

from .tracker import DATES, design, project, sample
from .transport import lk


def norm(x):
    return np.linalg.norm(x, axis=-1)


def surface(frames, pos, dates=DATES):
    grid = np.stack(
        np.meshgrid(np.arange(2, 128, 4), np.arange(2, 128, 4)), axis=2
    ).reshape(-1, 2)
    src = np.concatenate((pos, grid)).astype("f")
    n = len(pos)
    gray = {t: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for t, im in frames.items()}
    bank = {
        t: cv2.GaussianBlur(im.astype("f"), (3, 3), 0.7) for t, im in frames.items()
    }
    initial = sample(bank[3], src)
    # Image-space velocities relative to the dominant camera warp.
    starts = []
    origin = src
    context = src[None] - pos[:, None]
    proximity = norm(context)
    ii = np.argsort(proximity, axis=1)[:, :48]
    weight = np.exp(-0.5 * (np.take_along_axis(proximity, ii, axis=1) / 7) ** 2)
    weight *= 0.25 + 0.75 * np.exp(-abs(initial[ii] - initial[:n, None]).mean(2) / 24)
    weight[:, 0] *= 3
    for direction in [-1, 1]:
        path = origin.copy()
        base = origin.copy()
        prev = 3
        support = np.ones(len(path))
        for t in sorted(
            [k for k in frames if (k - 3) * direction > 0], reverse=direction == -1
        ):
            beta = project(gray[prev], gray[t])
            step = (design(base.clip(-10, 137)) @ beta).astype("f")
            base += step
            pred = path + step
            q, r = lk(
                gray[prev], gray[t], path, pred, 7, 0 if abs(t - prev) == 1 else 1
            )
            ok = (norm(q - pred) < 5 * abs(t - prev)) & (r > 0.03)
            path = np.where(ok[:, None], q, pred)
            support *= np.minimum(1, r * 1.8 + 0.42) * ok
            elapsed = t - 3
            speed = (path - base) / elapsed
            stable = support * np.exp(-0.5 * (norm(speed) / 1.25) ** 2)
            if abs(elapsed) <= 5:
                starts.append((speed, stable, abs(elapsed)))
            if t in dates:
                # Vote for nearby paths which can continue through a gap.
                vs = np.stack([s for s, r, dt in starts])
                ws = np.stack([r * dt for s, r, dt in starts])
                early = (vs * ws[..., None]).sum(0) / (ws.sum(0)[:, None] + 0.02)
                confidence = ws.sum(0) / max(1, sum(dt for s, r, dt in starts))
                # Early and full tracks from the same patch must agree.
                steady = stable / (1 + (norm(speed - early) / 0.5) ** 2)
                v = np.concatenate((speed[ii], early[ii]), 1)
                w = np.concatenate(
                    (4.5 * steady[ii] * weight, confidence[ii] * weight), 1
                )
                # IRLS with a starting value from the point's short track.
                prior = early[:n]
                for c in (0.75, 0.45, 0.3):
                    a = w / (1 + (norm(v - prior[:, None]) / c) ** 2)
                    prior = (a[:, :, None] * v).sum(1) / (a.sum(1)[:, None] + 0.35)
                yield (
                    t,
                    {
                        "local": base[:n] + prior * elapsed,
                        "early": base[:n] + early[:n] * elapsed,
                        "reliable": steady[:n],
                        "track": path[:n],
                        "camera": base[:n].copy(),
                        "conf": confidence[:n],
                        "velocity": early[:n],
                        "consensus": prior,
                    },
                )
            prev = t
