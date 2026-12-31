"""Store a camera-compensated residual velocity per quantized scene point."""

import numpy as np

from . import match

TIMES = np.array([0, 3, 7, 9, 13, 15, 19, 21])
PARTNERS = (1, 2, 1, 4, 3, 6, 5, 6)


def measure(images, src, o, r, cloud):
    """Flow is measured between source frames. No query frame participates."""
    if images.shape != (8, 128, 128, 3) or images.dtype != np.uint8 or len(src) != 8:
        raise ValueError("expected eight calibrated source views")
    p = o + (cloud[:, :3].astype(float) - 127.5) * (r / 128)
    speed = np.zeros((len(p), 2), np.int8)
    for i, k in enumerate(PARTNERS):
        ids = np.flatnonzero(cloud[:, 5] >> 5 == i)
        if not len(ids):
            continue
        uv, z = src[i].project(p[ids])
        xy, end_z = src[k].project(p[ids])
        pixels = (2 * np.rint((uv - 1) / 2) + 1).clip(1, 127).astype(int)
        # match returns a negated backward field from its second argument.
        field = -match.displacement(images[k], images[i])
        delta = field[pixels[:, 1], pixels[:, 0]] - (xy - uv)
        ok = (z > 0) & (end_z > 0)
        speed[ids[ok]] = (
            np.rint(delta[ok] * 8 / (TIMES[k] - TIMES[i]))
            .clip(-128, 127)
            .astype(np.int8)
        )
    return speed


def move(cloud, speed, src, o, r, t, *, mode="motion", tau=1.25, strength=1.0):
    """Back-project the residual on a plane through the sample at source depth."""
    if (
        speed.shape != (len(cloud), 2)
        or speed.dtype != np.int8
        or len(src) != 8
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError("expected two signed bytes per point and valid calibration")
    if (
        not np.isfinite(tau)
        or tau <= 0
        or not np.isfinite(t)
        or not np.isfinite(strength)
    ):
        raise ValueError("invalid time or strength")
    if mode not in ("static", "time", "motion", "shuffle", "reverse"):
        raise ValueError("unknown motion control")
    dest = cloud.copy()
    tag = cloud[:, 5] >> 5
    dt = t - TIMES[tag]
    gains = np.ones(len(cloud), float)
    if mode == "static":
        return dest, gains
    gains = np.exp(-(np.abs(dt) - np.abs(dt).min()) / tau)
    if mode == "time":
        return dest, gains
    rng = np.random.default_rng(328)
    for i, c in enumerate(src):
        ids = np.flatnonzero(tag == i)
        if not len(ids):
            continue
        p = o + (cloud[ids, :3].astype(float) - 127.5) * (r / 128)
        uv, z = c.project(p)
        velocity = speed[ids].astype(float) / 8
        if mode == "shuffle":
            velocity = rng.permutation(velocity)
        if mode == "reverse":
            velocity = -velocity
        offset = velocity * strength * np.clip(t - TIMES[i], -4, 4)
        next_xyz = c.center + c.rays(uv + offset) * z[:, None]
        keys = np.rint((next_xyz - o) * (128 / r) + 127.5)
        keep = (z > 0) & ((keys >= 0) & (keys < 256)).all(1)
        dest[ids[keep], :3] = keys[keep].astype(np.uint8)
    return dest, gains


# Magnitudes in eighths of a pixel per frame. Fifteen levels and one invalid code.
LEVELS = np.array([-96, -48, -24, -12, -6, -3, -1, 0, 1, 3, 6, 12, 24, 48, 96], np.int8)


def pack(speed):
    if speed.dtype != np.int8 or speed.ndim != 2 or speed.shape[1] != 2:
        raise ValueError("expected N x 2 signed bytes")
    q = np.abs(speed.astype(np.int16)[:, :, None] - LEVELS).argmin(-1)
    return (16 * q[:, 0] + q[:, 1]).astype(np.uint8)


def unpack(code):
    if (
        code.dtype != np.uint8
        or code.ndim != 1
        or np.any((code & 15) == 15)
        or np.any(code >= 240)
    ):
        raise ValueError("invalid motion bytes")
    return np.column_stack([LEVELS[code >> 4], LEVELS[code & 15]])


def project(cloud, o, r, camera):
    xyz = o + (cloud[:, :3].astype(float) - 127.5) * (r / 128)
    return camera.project(xyz)
