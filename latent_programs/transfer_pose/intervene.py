"""Simulator counterfactuals for evaluation only. No inference depends on this file."""

import json
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from tree.capture import NAMES, frames, setup

from .fresh import ROOT, cameras, render


def generate(name, codes):
    robot, joints, set_pose, focus, distance = setup(name)
    set_pose(np.zeros(len(joints)))
    rest = frames(robot)
    views = cameras(focus, distance, True)
    with np.load(ROOT / f"{name}_eval.npz") as data:
        actions = data["actions"]
        query = data["query"]
    requested = np.where(np.array(codes[-1]) < 128, 217, 38)
    images, masks, transforms = [], [], []
    for t in (10, 12):
        set_pose(actions[t])
        for j, cam in enumerate(views):
            np.testing.assert_array_equal(render(cam, 128)[3], query[3 * (t - 10) + j])
        for i, byte in enumerate(requested):
            desired = actions[t].copy()
            desired[i] = byte / 255
            set_pose(desired)
            transforms.append(frames(robot) @ np.linalg.inv(rest))
            for cam in views:
                _, _, rgb, link = render(cam, 128)
                images.append(rgb)
                masks.append(link >= 0)
    k = len(joints)
    np.savez_compressed(
        ROOT / f"{name}_targets.npz",
        requested=requested,
        images=np.stack(images).reshape(2, k, 3, 128, 128, 3),
        masks=np.stack(masks).reshape(2, k, 3, 128, 128),
        transforms=np.stack(transforms).reshape(2, k, -1, 4, 4),
    )
    print(name, requested, flush=True)


if __name__ == "__main__":
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    estimates = json.loads(Path("run/pose_color_fresh.json").read_text())["robots"]
    for name in NAMES:
        generate(name, estimates[name]["codes"])
    p.disconnect()
