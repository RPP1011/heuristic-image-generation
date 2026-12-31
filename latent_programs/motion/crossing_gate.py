"""Detect projected approaches of foreign samples at a fixed scene address."""

import numpy as np
from scipy.spatial import cKDTree

from . import anchor, appearance, crossing

# Risk cutoffs for the fixed controls. All gates operate on the same IDs.
CUT = {"patch": 35.0, "crossing": 52.0, "speed": 75.0, "reversed": 52.0}


def evidence(base, moved, speed, gains, o, r, camera, t, commands, appearance_codes):
    before, _ = crossing.project(base, o, r, camera)
    after, depth = crossing.project(moved, o, r, camera)
    tree = cKDTree(after)
    velocities = np.linalg.norm(speed.astype(float) / 8, axis=1)
    out = []
    for cmd, code in zip(commands, appearance_codes, strict=True):
        key, _ = anchor.unpack(cmd["path"])
        xy, z = camera.project(o + (key - 127.5) * (r / 128))
        ids = np.array(sorted(tree.query_ball_point(xy, 10)), int)
        ids = ids[depth[ids] > 0]
        old = np.linalg.norm(before[ids] - xy, axis=1)
        new = np.linalg.norm(after[ids] - xy, axis=1)
        mass = gains[ids] * np.exp(-0.5 * (new / 3.5) ** 2)
        mass /= mass.sum() + 0.05
        toward = mass * np.clip((old - new) / 3, 0, 1)
        away = mass * np.clip((new - old) / 3, 0, 1)
        fast = mass * velocities[ids] / (0.7 + velocities[ids])
        patch = appearance.errors(code, crossing.TIMES, t)["linear"]
        risk = {
            "patch": patch,
            "crossing": float(patch + 120 * toward.sum()),
            "speed": float(patch + 120 * fast.sum()),
            "reversed": float(patch + 120 * away.sum()),
        }
        best = int(ids[toward.argmax()]) if toward.sum() > 0 else None
        out.append(
            {
                "pixel": xy.tolist(),
                "in_front": bool(z > 0),
                "risk": risk,
                "strongest": best,
                "count": len(ids),
            }
        )
    return out
