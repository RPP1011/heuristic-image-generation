"""Prefer the dominant surface of a selected object when changing its color."""

import numpy as np

from regions.palette import recolor as _paint


def _appearance(rgb):
    # Brightness and opponent color on different scales. Normalize chroma
    # for shading, with a floor so near-black quantization noise stays small.
    light = rgb.mean(axis=1, keepdims=True)
    chroma = (rgb - light) / (rgb.max(axis=1, keepdims=True) + 6)
    return np.hstack((light / 9, chroma / 0.40))


def _surface(rgb, weight):
    # Pool 5-bit RGB into 8 bins per channel. Score nearby colors together
    # so that a flat stripe need not beat a much larger shaded surface.
    index = (rgb.astype(int) // 4) @ [64, 8, 1]
    mass = np.bincount(index, weights=weight)
    bins = np.flatnonzero(mass)
    sums = [np.bincount(index, weights=weight * channel)[bins] for channel in rgb.T]
    centers = _appearance(np.stack(sums, axis=1) / mass[bins, None])
    # The densest 32 bins are candidate modes. All occupied bins vote.
    peaks = centers[np.argsort(-mass[bins], kind="stable")[:32]]
    d2 = ((peaks[:, None] - centers) ** 2).sum(axis=2)
    mode = peaks[np.argmax(np.exp(-d2) @ mass[bins])]
    distance = np.linalg.norm(_appearance(rgb) - mode, axis=1)
    # Full strength on similar cells, fading to zero for distinct materials.
    fade = np.clip((distance - 0.55) / 0.90, 0, 1)
    return 1 - fade**2 * (3 - 2 * fade)


def recolor(code, mask, color=None):
    """Tint the main material, leaving contrasting markings and detail slots intact.

    Appearance is inferred from the selected cell colors only. Distinct parts
    made of similar colors will receive the same treatment.
    """
    src = np.asarray(code)
    alpha = np.asarray(mask, dtype=np.float32)
    if src.ndim != 3 or src.shape[-1] != 5 or src.dtype != np.uint8:
        raise ValueError("code must be an H x W x 5 uint8 array")
    if alpha.shape != src.shape[:2] or not ((alpha >= 0) & (alpha <= 1)).all():
        raise ValueError("mask must match the grid and contain opacities in [0, 1]")
    selected = alpha > 0
    if color and selected.any():
        alpha = alpha.copy()
        rgb = src[..., :3][selected].astype(np.float32)
        alpha[selected] *= _surface(rgb, alpha[selected])
    return _paint(src, alpha, color)
