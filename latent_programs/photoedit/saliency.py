"""Single foreground color proposal, without semantic recognition or training."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# HSV degrees: center, full membership radius, zero membership radius.
_BANDS = {
    "red": (0, 10, 20),
    "orange": (30, 10, 17),
    "yellow": (56, 11, 20),
    "green": (119, 33, 52),
    "blue": (220, 23, 39),
    "pink": (331, 17, 31),
    "purple": (278, 22, 36),
}


def _membership(rgb, color):
    hue, sat, value = np.asarray(
        Image.fromarray(rgb).convert("HSV"), dtype=np.float32
    ).transpose(2, 0, 1)
    center, inner, outer = _BANDS[color]
    angle = np.abs((hue * (360 / 255) - center + 180) % 360 - 180)
    membership = ((outer - angle) / (outer - inner)).clip(0, 1)
    # Require both absolute and relative channel separation, so nearly black
    # and nearly neutral pixels do not get an arbitrary hue label.
    chroma = sat * value / 255
    return membership * ((sat - 22) / 58).clip(0, 1) * ((chroma - 9) / 34).clip(0, 1)


def _foreground(rgb, frame, support):
    """Downweight colors frequent along the outer frame, including sky or grass."""
    border = rgb[frame].astype(np.int32)
    keys = (border // 32) @ np.array([64, 8, 1])
    mass = np.bincount(keys, minlength=512)
    common = np.flatnonzero(mass >= len(keys) * 0.04)
    novelty = np.ones(frame.shape, dtype=np.float32)
    if len(common):
        sums = np.column_stack(
            [np.bincount(keys, channel, minlength=512) for channel in border.T]
        )
        centers = sums[common] / mass[common, None]
        distance, _ = cKDTree(centers).query(rgb[support])
        novelty[support] = np.clip((distance - 12) / 52, 0, 1)
    return novelty, len(common)


def locate(rgb, color, noun, model):
    """Return H×W float32 edit strengths and a JSON-safe selection report.

    This independent baseline ignores the requested noun and the model.
    It selects one prominent target-colored region. Two equally salient
    objects or a subject matching a common border color can defeat it.
    """
    image = np.asarray(rgb)
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or not image.size
        or image.dtype != np.uint8
    ):
        raise ValueError("expected a nonempty H x W x 3 uint8 image")
    if color not in _BANDS:
        raise ValueError(f"unsupported source hue {color!r}")
    h, w = image.shape[:2]
    tint = _membership(image, color)
    out = np.zeros_like(tint, dtype=np.float32)
    margin = max(1, round(min(h, w) * 0.035))
    frame = np.ones((h, w), bool)
    frame[margin:-margin, margin:-margin] = False
    novelty, n_colors = _foreground(image, frame, tint > 0)
    confidence = tint * novelty
    trace = {
        "method": "border-saliency",
        "color": color,
        "noun_used": False,
        "border_colors": n_colors,
        "candidates": 0,
        "pixels": 0,
    }
    # Join narrow interruptions for ranking only. Exact hue and background
    # constraints are reapplied to every output pixel after region selection.
    high = confidence >= 0.3
    radius = max(1, round(min(h, w) * 0.006))
    groups, n = ndi.label(ndi.maximum_filter(high, size=2 * radius + 1))
    labels = groups * high
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    ids = np.flatnonzero(areas >= max(4, h * w * 0.0005))
    ids = ids[ids > 0]
    if not len(ids):
        trace["reason"] = "no distinct foreground color region"
        return out, trace

    # Favor well-supported regions with color contrast against a wider
    # neighborhood, then penalize border occupancy and distance from center.
    surround = ndi.uniform_filter(confidence, size=2 * margin + 1)
    contrast = np.maximum(0, confidence - surround)
    evidence = confidence * (0.5 + contrast)
    rows, cols = np.asarray(ndi.center_of_mass(high, labels, ids)).T
    centrality = ((rows + 0.5) / h - 0.5) ** 2 + ((cols + 0.5) / w - 0.5) ** 2
    contact = np.bincount(labels[frame], minlength=n + 1)[ids] / areas[ids]
    total = np.bincount(labels.ravel(), evidence.ravel(), minlength=n + 1)[ids]
    score = total / np.sqrt(areas[ids]) * np.exp(-2 * centrality - 4 * contact)
    winner = int(score.argmax())
    selected = int(ids[winner])
    trace.update(
        candidates=len(ids),
        area=int(areas[selected]),
        border_fraction=float(contact[winner]),
        score=float(score[winner]),
    )
    if areas[selected] > 0.8 * h * w:
        trace["reason"] = "region covers most of the frame"
        return out, trace

    take = (groups == selected) & (confidence > 0)
    out[take] = confidence[take]
    y, x = np.nonzero(take)
    trace.update(
        pixels=int(take.sum()),
        box_xyxy=[int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
    )
    return out, trace
