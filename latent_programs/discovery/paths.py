"""Development only. RGB camera-relative, landmark and patch trajectories."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from motion.source import scenes

from .consensus import expedition, support
from .corpus import OUT
from .launch import launch
from .surface import surface
from .temporal import edit_report, evaluate, write
from .tracker import DATES, candidates, flow, sample
from .transport import follow


def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def recover(frames, pos, dates=DATES):
    _speed, _base, departure, gain, _err = launch(frames, pos)
    early = support(frames, pos)
    moving = (departure > 1.5) & (gain > 0.08) & (early[2] > 4)
    patch = expedition(frames, pos, dates, early[2] > 3)
    landmarks = follow(frames, pos, dates, h=5)
    nearby = surface(frames, pos, dates)
    chain = pos.copy()
    last = 3
    for t in sorted(k for k in frames if k > 3):
        chain = chain + sample(flow(gray(frames[last]), gray(frames[t])), chain)
        last = t
        if t not in dates:
            continue
        i, pred, magnitude = next(patch)
        j, transport = next(landmarks)
        k, local = next(nearby)
        assert i == j == k == t
        still = candidates(frames[3], frames[t], pos, local["local"], local["early"])
        # Interpolate only when both paths arrive in the same neighborhood.
        distances = np.linalg.norm(pred - transport, axis=1)
        motion = (
            pred + (transport - pred) * (0.43 / (1 + (distances / 6) ** 2))[:, None]
        )
        dynamic = moving | ((early[2] > 9) & (local["conf"] < 0.11) & (magnitude > 1.5))
        combined = np.where(dynamic[:, None], motion, still)
        yield (
            t,
            {
                "fixed": pos,
                "chain": chain,
                "camera": local["camera"],
                "bound": still,
                "sparse": transport,
                "combined": combined,
            },
        )


def interpolate(frames, pos):
    assert all(k not in frames for k in DATES)
    obs = dict(recover(frames, pos, (9, 10, 12, 15, 16, 18, 21, 22)))
    for t in DATES:
        out = {k: 2 * v - obs[t - 2][k] for k, v in obs[t - 1].items()}
        out["inter_combined"] = (
            0.5 * (obs[t - 1]["combined"] + obs[t + 1]["combined"])
            if t + 1 in obs
            else out["combined"]
        )
        yield t, out


def run(s):
    return evaluate(s, development="paths")


def main():
    folder = OUT / "paths"
    folder.mkdir(exist_ok=True)
    by, seg, rows = {}, {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k in (24, 25):
            batch = list(scenes("test", k, True))
            for s in batch:
                seg[str(s["id"])] = s["seg"]
            for key, measurements, edits in pool.map(run, batch):
                by[key] = edits
                rows += measurements
    write(rows, edit_report(by, seg, folder), folder)


if __name__ == "__main__":
    main()
