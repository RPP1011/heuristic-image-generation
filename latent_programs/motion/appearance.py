"""Save one photometric mismatch byte per observed time at edit compilation."""

import cv2
import numpy as np

from . import anchor


def observe(rgb, cams, o, r, path, click):
    """Search the projection of a source click with a small translation allowance."""
    rgb = np.asarray(rgb)
    if rgb.shape != (8, 128, 128, 3) or rgb.dtype != np.uint8 or len(cams) != 8:
        raise ValueError("expected eight calibrated source views")
    key, _ = anchor.unpack(path)
    guess = o + (key - 127.5) * (r / 128)
    _, depth = cams[0].project(guess)
    click = np.asarray(click, dtype=float)
    if (
        depth <= 0
        or click.shape != (2,)
        or not np.isfinite(click).all()
        or np.any((click < 0) | (click >= 128))
    ):
        raise ValueError("invalid source click")
    point = cams[0].center + depth * cams[0].rays(click)
    grid = np.indices((5, 5)).transpose(1, 2, 0)[..., ::-1] - 2
    shifts = grid.reshape(-1, 2)

    def sample(image, uv):
        return cv2.remap(
            image,
            uv.astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(float)

    patch = sample(rgb[0], click + grid)
    penalties = np.linalg.norm(shifts, axis=1) * 6
    result = []
    for image, cam in zip(rgb, cams, strict=True):
        uv, z = cam.project(point)
        if z <= 0 or np.any((uv < 0) | (uv >= 128)):
            result.append([255] * 4)
            continue
        coords = uv + shifts[:, None, None, :] + grid
        crop = sample(image, coords.reshape(-1, 5, 2)).reshape(-1, 5, 5, 3)
        diff = np.abs(crop - patch).mean(-1)
        small = diff[:, 1:4, 1:4].mean((1, 2))
        wide = diff.mean((1, 2))
        result.append(
            [
                small[12],
                (small + penalties).min(),
                (wide + penalties).min(),
                diff[12, 2, 2],
            ]
        )
    q = np.rint(result).clip(0, 255).astype(np.uint8)
    return {
        name: a.tobytes().hex()
        for name, a in zip(("fixed", "search", "wide", "center"), q.T, strict=True)
    }


def errors(code, times, query):
    vals = np.frombuffer(bytes.fromhex(code), np.uint8).astype(float)
    times = np.asarray(times, float)
    if (
        len(vals) != 8
        or times.shape != (8,)
        or not np.all(np.diff(times) > 0)
        or not np.isfinite(query)
    ):
        raise ValueError("expected eight bytes, increasing times, and a finite query")
    k = np.searchsorted(times, query, side="right")
    left = max(0, k - 1)
    right = min(7, k)
    nearest = left if abs(times[left] - query) <= abs(times[right] - query) else right
    return {
        "linear": float(np.interp(query, times, vals)),
        "nearest": float(vals[nearest]),
        "mean": float(vals.mean()),
        "worst": float(max(vals[left], vals[right])),
        "best": float(min(vals[left], vals[right])),
    }


def visible(code, times, query, cutoff=35):
    """Read one eight-byte track. Queries beyond the last observation hold it."""
    mismatch = errors(code, times, query)["linear"]
    return mismatch <= cutoff, {"mismatch": mismatch, "cutoff": cutoff}
