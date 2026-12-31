"""Recolor an explicit soft selection directly in the 5-bit RGB latent grid."""

import numpy as np

# Midtones in the decoder's 0..31 units. Leave headroom for highlights.
PALETTE = {
    "black": (4, 4, 4),
    "white": (28, 28, 28),
    "gray": (16, 16, 16),
    "grey": (16, 16, 16),
    "red": (26, 4, 4),
    "orange": (30, 14, 2),
    "yellow": (30, 26, 3),
    "green": (4, 20, 7),
    "blue": (3, 10, 26),
    "purple": (15, 5, 22),
    "pink": (30, 13, 21),
    "brown": (15, 8, 4),
    "teal": (2, 16, 16),
    "cyan": (4, 26, 28),
    "magenta": (26, 3, 23),
    "violet": (16, 6, 27),
    "lime": (17, 27, 3),
    "beige": (27, 24, 19),
    "gold": (28, 20, 4),
    "silver": (22, 23, 24),
    "navy": (3, 5, 13),
    "maroon": (14, 2, 5),
    "indigo": (9, 4, 19),
    "turquoise": (5, 25, 23),
    "crimson": (26, 2, 7),
    "olive": (16, 16, 4),
    "coral": (30, 14, 11),
    "lavender": (24, 20, 29),
    "burgundy": (15, 2, 6),
    "ivory": (30, 29, 24),
    "tan": (25, 20, 15),
    "peach": (30, 22, 17),
    "amber": (30, 21, 2),
    "copper": (22, 12, 6),
    "emerald": (3, 19, 12),
    "ochre": (24, 14, 4),
}


def recolor(code, mask, color=None):
    """Return a copy with one tint, preserving pattern IDs and detail gains.

    The supplied mask sets per-cell opacity. Center the tint on the weighted
    mean brightness, then shade each cell toward black or white according to
    its original lightness. A soft knee avoids clipping high-contrast regions.
    """
    src = np.asarray(code)
    alpha = np.asarray(mask, dtype=np.float32)
    if src.ndim != 3 or src.shape[-1] != 5 or src.dtype != np.uint8:
        raise ValueError("code must be an H x W x 5 uint8 array")
    if alpha.shape != src.shape[:2] or not ((alpha >= 0) & (alpha <= 1)).all():
        raise ValueError("mask must match the grid and contain opacities in [0, 1]")
    out = src.copy()
    if color is None or color == "":
        return out
    name = color.strip().lower()
    if name not in PALETTE:
        raise ValueError(f"unknown color {color!r}")
    selected = alpha > 0
    if not selected.any():
        return out

    rgb = src[..., :3][selected].astype(np.float32)
    opacity = alpha[selected]
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    midpoint = np.average(luma, weights=opacity)
    shade = np.tanh((luma - midpoint) / 16)[:, None]
    base = np.array(PALETTE[name], dtype=np.float32)
    # Constrain the opposite extreme for neutral black and white materials.
    shadows = 0.42 if name == "white" else 0.85
    highlights = {"black": 0.28, "white": 0.95}.get(name, 0.60)
    tint = base + shade * np.where(shade < 0, shadows * base, highlights * (31 - base))
    blended = rgb + opacity[:, None] * (tint - rgb)
    out[..., :3][selected] = np.rint(blended).clip(0, 31).astype(np.uint8)
    return out
