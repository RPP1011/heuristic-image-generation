"""Experimental luminance-first material edits on the discrete region grid.

Use this in place of regions.palette.recolor for a separate development
comparison. The frozen region model does not import this module.
"""

import numpy as np

from regions.palette import PALETTE

_LUMA = np.array([0.299, 0.587, 0.114])


def _median(values, weights):
    """Weighted median with the midpoint convention at exact half mass."""
    order = values.argsort()
    cumulative = weights[order].cumsum()
    half = cumulative[-1] / 2
    low = cumulative.searchsorted(half)
    high = cumulative.searchsorted(half, side="right")
    return (values[order[low]] + values[order[high]]) / 2


def _smooth(field):
    """Separable five-cell binomial filter. Normalize by mask mass later."""
    for axis in (0, 1):
        v = np.moveaxis(field, axis, 0)
        pad = np.pad(v, ((2, 2), (0, 0)), mode="constant")
        v = sum(w * pad[i : i + len(v)] for i, w in enumerate((1, 4, 6, 4, 1)))
        field = np.moveaxis(v, 0, axis)
    return field


def _tone(luma, alpha, midtone):
    """Move the middle tone and restore lost contrast at local edges."""
    selected = alpha > 0
    pivot = _median(luma[selected], alpha[selected])
    # Anchor the two tails to black and white. Cap expansion so the tint
    # does not amplify tiny fluctuations in a nearly uniform surface.
    shadow = min(1.25, midtone / max(pivot, 1))
    light = min(1.25, (31 - midtone) / max(31 - pivot, 1))
    mapped = midtone + (luma - pivot) * np.where(luma < pivot, shadow, light)
    # Estimate how much signed detail the mapping lost, comparing each
    # cell with its masked neighborhood. Limit restoration to three steps
    # and only add contrast where the transfer would have compressed it.
    lost = luma - mapped
    mass = _smooth(alpha)[selected]
    detail = lost[selected] - _smooth(lost * alpha)[selected] / mass
    source = luma[selected] - _smooth(luma * alpha)[selected] / mass
    original = luma[selected]
    restore = (detail * source > 0) & ((original - pivot) * source > 0)
    tone = (mapped[selected] + np.where(restore, detail.clip(-3, 3), 0)).clip(0, 31)

    # Protect dark marks and specular highlights when they stand out from
    # their neighbors. A flat black or white surface remains recolorable.
    extreme = (1 - np.minimum(original, 31 - original) / 5).clip(0, 1)
    contrast = ((np.abs(source) - 2) / 4).clip(0, 1)
    return tone + contrast * extreme * (original - tone)


def recolor(code, mask, color=None, *, strength=1.0):
    """Tint an H×W×5 uint8 code, retaining IDs, gains and unselected cells.

    The 0..1 mask controls both opacity and which cells influence the shading
    estimate. Strength controls only the final interpolation. An empty tint
    or zero strength leaves the returned copy identical to the input.
    """
    src = np.asarray(code)
    alpha = np.asarray(mask, dtype=float)
    if src.ndim != 3 or src.shape[2] != 5 or src.dtype != np.uint8:
        raise ValueError("expected H x W x 5 uint8 codes")
    if alpha.shape != src.shape[:2] or not ((0 <= alpha) & (alpha <= 1)).all():
        raise ValueError("expected a matching mask with opacity in [0, 1]")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    output = src.copy()
    if color is None or color == "":
        return output
    name = color.strip().lower()
    if name not in PALETTE:
        raise ValueError(f"unknown color {color!r}")
    active = alpha > 0
    if not active.any() or strength == 0:
        return output

    base = np.array(PALETTE[name], dtype=float)
    midtone = base @ _LUMA
    y = _tone(src[..., :3] @ _LUMA, alpha, midtone)

    # Move from neutral grey along the target chroma direction, stopping
    # at the first channel boundary. This keeps luminance and hue intact
    # before rounding, even in bright glints and deep shadows.
    chroma = base - midtone
    tint = np.repeat(y[:, None], 3, axis=1)
    if base.max() != base.min():
        scale = np.minimum(y / -chroma.min(), (31 - y) / chroma.max())
        tint += np.minimum(scale, 1)[:, None] * chroma
    old = src[..., :3][active].astype(float)
    edited = old + strength * alpha[active, None] * (tint - old)
    output[..., :3][active] = np.rint(edited).clip(0, 31).astype(np.uint8)
    return output
