"""Generate passive, overlapping joint trajectories and separate future truth."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from tree.capture import FOV, NAMES, frames, render, setup

ROOT = Path("cache/passive")


def capture(name):
    robot, joints, set_pose, focus, distance = setup(name)
    rng = np.random.default_rng(12377 + NAMES.index(name))
    k = len(joints)
    speed = rng.uniform(0.20, 0.41, k)
    phase = rng.uniform(-np.pi, np.pi, k)
    ts = np.arange(13)[:, None]
    actions = (
        0.5
        + 0.43 * np.sin(speed * ts + phase)
        + 0.055 * np.sin(0.53 * ts + phase[::-1])
    )
    state = []
    samples = []
    test = []
    for t, action in enumerate(actions):
        set_pose(action)
        state.append(frames(robot))
        if t <= 10:
            samples.extend(render(focus, distance, i) for i in range(6))
        if t >= 10:
            test.extend(render(focus, distance, i, True) for i in range(3))
    transforms = np.stack(state) @ np.linalg.inv(state[10])
    poses, d, rgb, links = map(np.stack, zip(*samples))
    cameras, _, images, query = map(np.stack, zip(*test))
    focal = 96 / np.tan(np.deg2rad(FOV / 2))
    rgb = rgb.reshape(11, 6, 192, 192, 3)
    depth = d.reshape(11, 6, 192, 192)
    poses = poses[:6]
    np.savez_compressed(ROOT / f"{name}_rgb.npz", rgb=rgb)
    np.savez_compressed(
        ROOT / f"{name}_sensor.npz", poses=poses, focal=focal, depth=depth
    )
    np.savez_compressed(
        ROOT / f"{name}_eval.npz",
        poses=poses,
        focal=focal,
        depth=depth,
        transforms=transforms,
        links=links.reshape(depth.shape),
        cameras=cameras,
        images=images,
        query=query,
        actions=actions,
    )
    print(name, "captured", flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    for name in sys.argv[1:] or NAMES:
        capture(name)
    p.disconnect()
