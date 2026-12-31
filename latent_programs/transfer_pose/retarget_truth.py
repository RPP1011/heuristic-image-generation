"""Simulator targets for evaluation of normalized command mapping only."""

import numpy as np
import pybullet as p
import pybullet_data

from tree.capture import DEV, NAMES, frames, setup

from .fresh import ROOT, cameras, render


def capture(source, target):
    _, src, _, _, _ = setup(source)
    robot, dst, pose, focus, distance = setup(target)
    with np.load(ROOT / f"{source}_eval.npz") as f:
        values = f["actions"][:11]
    base = np.zeros((len(values), len(dst)))
    for a, b in zip(np.argsort(src), np.argsort(dst), strict=False):
        base[:, b] = values[:, a]
    pose(np.zeros(len(dst)))
    rest = np.linalg.inv(frames(robot))
    poses, refs = [], []
    for t, q in enumerate(base):
        pose(q)
        poses.append(frames(robot) @ rest)
        if t in [0, 5, 10]:
            refs.extend(render(cam, 128) for cam in cameras(focus, distance, True))
    cam, _, rgb, links = map(np.stack, zip(*refs, strict=True))
    np.savez_compressed(
        ROOT / f"to_{source}_{target}.npz",
        values=base,
        poses=poses,
        cameras=cam,
        rgb=rgb,
        mask=links >= 0,
    )


if __name__ == "__main__":
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    for source in DEV:
        for target in NAMES:
            if target not in DEV:
                capture(source, target)
    p.disconnect()
