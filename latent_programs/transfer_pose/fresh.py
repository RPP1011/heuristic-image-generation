"""Render new passive trajectories with disjoint azimuths and sealed future views."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from tree.capture import FAR, FOV, NAMES, NEAR, frames, setup

ROOT = Path("cache/transfer_pose")
SENSOR_YAW = tuple((135 * i + 5 + 30) % 360 for i in range(6))
SENSOR_PITCH = (18, -26, 36, -12, 18, -26)
QUERY_YAW = tuple(a + 30 for a in (26, 147, 264))
QUERY_PITCH = (12, -17, 27)


def trajectory(name, k):
    """Independent smooth speed changes and reversals, with no single-control step."""
    rng = np.random.default_rng(84721 + NAMES.index(name))
    t = np.arange(13)[:, None]
    for _ in range(100):
        speed = rng.uniform(0.39, 0.52, k)
        phase, timing = rng.uniform(-np.pi, np.pi, size=(2, k))
        theta = phase + speed * (t + 0.5 * np.sin(0.72 * t + timing))
        action = 0.5 + 0.45 * np.sin(theta)
        steps = np.diff(action, axis=0)
        reverse = (steps[1:10] * steps[:9] < 0).any(0)
        if reverse.all() and (np.abs(steps) >= 0.001).all():
            return action
    raise RuntimeError("failed to construct a fully coupled clip")


def cameras(focus, distance, query=False):
    yaws, pitches = (QUERY_YAW, QUERY_PITCH) if query else (SENSOR_YAW, SENSOR_PITCH)
    return [
        p.computeViewMatrixFromYawPitchRoll(focus, distance, yaw, pitch, 0, 2)
        for yaw, pitch in zip(yaws, pitches, strict=True)
    ]


def render(view, n):
    """Match tree.capture's TinyRenderer projection and background convention."""
    projection = p.computeProjectionMatrixFOV(FOV, 1, NEAR, FAR)
    _, _, rgba, buffer, seg = p.getCameraImage(
        n,
        n,
        view,
        projection,
        shadow=0,
        renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
    )
    z = NEAR * FAR / (FAR - (FAR - NEAR) * buffer)
    depth = np.where(buffer < 0.99999, np.rint(z * 1000), 0).astype("uint16")
    return (
        np.linalg.inv(np.reshape(view, (4, 4)).T),
        depth,
        rgba[:, :, :3],
        (seg >> 24).astype("int16"),
    )


def capture(name):
    robot, joints, set_pose, focus, distance = setup(name)
    sensor = cameras(focus, distance)
    query = cameras(focus, distance, query=True)
    set_pose(np.zeros(len(joints)))
    rest = frames(robot)
    actions = trajectory(name, len(joints))
    states, samples, held = [], [], []
    for t, action in enumerate(actions):
        set_pose(action)
        states.append(frames(robot))
        if t <= 10:
            samples.extend(render(view, 192) for view in sensor)
        if t >= 10:
            held.extend(render(view, 128) for view in query)
    poses, depth, rgb, links = map(np.stack, zip(*samples))
    target, z, images, masks = map(np.stack, zip(*held))
    observation = {
        "poses": poses[:6],
        "focal": 96 / np.tan(np.deg2rad(FOV / 2)),
        "depth": depth.reshape(11, 6, 192, 192),
    }
    if not observation["depth"].any(axis=(2, 3)).all():
        raise ValueError(f"{name} has an empty sensor frame")
    np.savez_compressed(ROOT / f"{name}_sensor.npz", **observation)
    np.savez_compressed(ROOT / f"{name}_rgb.npz", rgb=rgb.reshape(11, 6, 192, 192, 3))
    np.savez_compressed(
        ROOT / f"{name}_eval.npz",
        **observation,
        transforms=np.stack(states) @ np.linalg.inv(states[10]),
        rest_to_frame=np.stack(states) @ np.linalg.inv(rest),
        links=links.reshape(observation["depth"].shape),
        cameras=target,
        images=images,
        query=masks,
        query_z=z,
        actions=actions,
    )
    print(name, "captured", flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        for name in sys.argv[1:] or NAMES:
            capture(name)
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
