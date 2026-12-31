"""Replay a learned part transform with the shared six-byte point decoder."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from motion.resolve import render
from motion.view3d import Camera

from .infer import unpack


def transform(x, active, code, amount=1.0):
    # Fractional screw motion around the inferred axis. At 1 recover the
    # measured endpoint and at 0 restore the rest pose.
    r, t = unpack(code)
    vec = Rotation.from_matrix(r).as_rotvec()
    partial = Rotation.from_rotvec(amount * vec).as_matrix()
    center = np.linalg.pinv(np.eye(3) - r, rcond=1e-6) @ t
    shift = t - (np.eye(3) - r) @ center
    moved = x.copy()
    moved[active] = (x[active] - center) @ partial.T + center + amount * shift
    return moved


def camera(pose, focal, side):
    return Camera(
        pose[:3, :3] * [-1, 1, -1],
        pose[:3, 3],
        np.full(2, focal * 128 / side),
        np.full(2, 63.5),
        0.0,
    )


def encode(points, maps):
    poses = [camera(pose, f, len(z)) for pose, f, z in maps]
    centers = np.stack([p.center for p in poses])
    sector = np.linalg.norm(centers[:, None] - centers[None, :8], axis=2).argmin(1)
    xyz = points[:, :3]
    origin = (xyz.min(0) + xyz.max(0)) / 2
    radius = np.linalg.norm(xyz - origin, axis=1).max() * 1.8
    rgb = np.rint(points[:, 3:6] * 31 / 255).astype(int) @ [1024, 32, 1]
    tags = sector[points[:, 6].astype(int)] * 32 + 31
    features = np.column_stack((rgb >> 8, rgb & 255, tags))
    return origin, radius, poses[:8], features


def draw(xyz, encoding, target):
    origin, radius, cams, features = encoding
    coords = np.rint((xyz - origin) * 128 / radius + 127.5)
    keep = ((coords >= 0) & (coords < 256)).all(1)
    cloud = np.column_stack((coords, features))[keep].astype(np.uint8)
    image, _ = render(cloud, origin, radius, cams, target)
    # Transparent space outside the projected point support becomes neutral.
    xy, z = target.project(
        origin + (cloud[:, :3].astype(float) - 127.5) * (radius / 128)
    )
    support = np.zeros((128, 128), np.uint8)
    uv = np.rint(xy).astype(int)
    x, y = uv[((uv >= 0) & (uv < 128)).all(1) & (z > 0)].T
    support[y, x] = 1
    mask = cv2.dilate(support, np.ones((3, 3), np.uint8)).astype(bool)
    image[~mask] = 232
    return image, mask
