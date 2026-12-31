"""Generate controlled observations from PyBullet's packaged URDFs. Evaluation data stay separate."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

ROOT = Path("cache/tree")
DEV = ("kuka", "a1")
ARMS = {
    # asset, rest angles by revolute index, control indices, excursion in radians
    "kuka": (
        "kuka_iiwa/model",
        [0, 0.55, 0.1, -1.1, 0, 0.65, 0],
        [0, 1, 3],
        [0.77, -0.6, 0.81],
    ),
    "panda": (
        "franka_panda/panda",
        [0, -0.47, 0.1, -1.78, 0, 1.32, 0.8],
        [0, 1, 3],
        [0.77, 0.72, 0.83],
    ),
    "xarm": (
        "xarm/xarm6_with_gripper",
        [0, -0.48, -1.32, 0, 0.7, 0],
        [0, 1, 2],
        [0.77, 0.7, 0.8],
    ),
}
LEGS = {
    "a1": ("a1/a1", [0.03, 0.67, -1.32], [0.55, -0.65, -0.79, 0.59]),
    "aliengo": ("aliengo/aliengo", [0.03, 0.71, -1.38], [0.59, -0.65, -0.79, 0.59]),
    "laikago": (
        "laikago/laikago_toes_zup",
        [0.03, 0.37, -0.53],
        [0.55, -0.65, -0.79, 0.59],
    ),
    "cheetah": (
        "mini_cheetah/mini_cheetah",
        [0.03, -0.66, 1.32],
        [0.55, 0.65, 0.79, -0.59],
    ),
    "vision": ("quadruped/vision60", [0.03, -0.68, 1.67], [0.36, 0.65, -0.79, -0.59]),
}
NAMES = tuple(ARMS) + tuple(LEGS)
NEAR, FAR = 0.1, 6.0
FOV = 45.0


def frames(robot):
    # Index zero represents the base.
    matrices = [np.eye(4)]
    for j in range(p.getNumJoints(robot)):
        pos, q = p.getLinkState(robot, j, computeForwardKinematics=True)[4:6]
        mat = np.eye(4)
        mat[:3, :3] = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
        mat[:3, 3] = pos
        matrices.append(mat)
    return np.stack(matrices)


def render(target, distance, idx, test=False):
    n = 128 if test else 192
    elevation = [18, -26, 36, -12][idx % 4] if not test else [12, -17, 27][idx]
    yaw = (idx * 135 + 5) if not test else [26, 147, 264][idx]
    v = p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, elevation, 0, 2)
    proj = p.computeProjectionMatrixFOV(FOV, 1, NEAR, FAR)
    _, _, rgba, buffer, seg = p.getCameraImage(
        n,
        n,
        v,
        proj,
        shadow=0,
        renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
    )
    depth = NEAR * FAR / (FAR - (FAR - NEAR) * buffer)
    d = np.where(buffer < 0.99999, np.rint(depth * 1000), 0).astype("uint16")
    return (
        np.linalg.inv(np.reshape(v, (4, 4)).T),
        d,
        rgba[:, :, :3],
        (seg >> 24).astype("int16"),
    )


def setup(name):
    p.resetSimulation()
    if name in ARMS:
        path, base, ids, deltas = ARMS[name]
        focus, distance = [0.24, 0, 0.47], 2.4
    else:
        path, base, deltas = LEGS[name]
        base = base * 4
        ids = [0, 1, 2, 4]
        focus, distance = [0, 0, -0.14], 1.64 if name != "vision" else 2.25
    robot = p.loadURDF(path + ".urdf", useFixedBase=True)
    moving = [
        i
        for i in range(p.getNumJoints(robot))
        if p.getJointInfo(robot, i)[2] == p.JOINT_REVOLUTE
    ]
    k = len(ids)
    order = np.random.default_rng(32 + NAMES.index(name)).permutation(k)
    joints = np.array([moving[j] for j in ids])[order]

    def set_pose(action):
        for j, v in zip(moving, base):
            p.resetJointState(robot, j, v)
        for j, v in zip(
            joints,
            np.array(base)[np.array(ids)[order]] + np.array(deltas)[order] * action,
            strict=True,
        ):
            p.resetJointState(robot, int(j), v)

    return robot, joints, set_pose, focus, distance


def generate(name, probe=False, rgb=False):
    robot, joints, set_pose, focus, distance = setup(name)
    k = len(joints)
    if rgb:
        views = []
        for action in np.vstack([np.zeros(k), np.eye(k)]):
            set_pose(action)
            views.append([render(focus, distance, i)[2] for i in range(8)])
        np.savez_compressed(ROOT / f"{name}_rgb.npz", views=views)
        return
    if probe:
        with np.load(ROOT / f"{name}_request.npz") as req:
            set_pose(req["action"])
            idx = int(req["index"])
        pose, image, _, _ = render(focus, distance, idx)
        np.savez_compressed(ROOT / f"{name}_probe.npz", depth=image, pose=pose)
        return

    # Reference ancestry over the selected, anonymized controls.
    owners = np.zeros((k, 1 + p.getNumJoints(robot)), bool)
    for j in range(p.getNumJoints(robot)):
        parent = p.getJointInfo(robot, j)[16]
        owners[:, j + 1] = owners[:, parent + 1] | (joints == j)
    parents = []
    for i, j in enumerate(joints):
        others = np.where(owners[:, j + 1] & (np.arange(k) != i))[0]
        parents.append(
            int(others[np.argmin(owners[others].sum(1))]) if len(others) else -1
        )
    set_pose(np.zeros(k))
    rest = frames(robot)
    poses, _, colors, links = map(
        np.stack, zip(*(render(focus, distance, i) for i in range(8)))
    )
    depths = []
    for action in np.vstack([np.zeros(k), np.eye(k)]):
        set_pose(action)
        depths.append([render(focus, distance, i)[1] for i in range(8)])
    np.savez_compressed(
        ROOT / f"{name}_sensor.npz",
        poses=poses,
        depth=depths,
        focal=96 / np.tan(np.deg2rad(FOV / 2)),
    )
    np.savez_compressed(ROOT / f"{name}_paint.npz", rgb=colors)
    actions = np.array([[1] * k, [0.6, 0.8, 0.45, 0.7][:k], [0.85, 0.35, 1, 0.55][:k]])
    samples = []
    transforms = []
    for action in actions:
        set_pose(action)
        transforms.append(frames(robot) @ np.linalg.inv(rest))
        samples.extend([render(focus, distance, i, True) for i in range(3)])
    cameras, _, images, query_links = map(np.stack, zip(*samples))
    np.savez_compressed(
        ROOT / f"{name}_eval.npz",
        parent=parents,
        owners=owners,
        links=links,
        actions=actions,
        transforms=transforms,
        cameras=cameras,
        images=images,
        query_links=query_links,
    )
    print(name, "captured", len(depths), "configurations", flush=True)


if __name__ == "__main__":
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    ROOT.mkdir(exist_ok=True, parents=True)
    probe = "--probe" in sys.argv
    for name in [s for s in sys.argv[1:] if s not in ("--probe", "--rgb")] or DEV:
        generate(name, probe, "--rgb" in sys.argv)
    p.disconnect()
