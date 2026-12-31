"""Localize a colored object by connected hue support and atlas silhouettes.

Useful when the noun's colored parts give a recognizable outline. No RGB
template matching or object classifier. A large connected background with
the same hue can hide the target or be mistaken for it.
"""

import math

import numpy as np
from PIL import Image
from scipy import ndimage

# Center, full-strength radius, cutoff radius in HSV degrees.
_HUES = {
    "red": (0, 12, 23),
    "orange": (30, 10, 19),
    "yellow": (57, 13, 24),
    "green": (119, 34, 57),
    "blue": (222, 28, 46),
    "purple": (279, 21, 39),
    "pink": (332, 20, 36),
}


def strength_map(rgb, color):
    center, inner, outer = _HUES[color]
    h, s, v = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype="f").transpose(
        2, 0, 1
    )
    distance = abs((h * (360 / 255) - center + 180) % 360 - 180)
    hue = np.clip((outer - distance) / (outer - inner), 0, 1)
    saturation = np.clip((s - 44) / 55, 0, 1)
    value = np.clip((v - 28) / 40, 0, 1)
    return hue * saturation * value


def _outline(mask):
    # Compare masks in a common frame and retain aspect as a separate cue.
    crop = Image.fromarray(mask.astype("f"))
    return np.asarray(crop.resize((24, 24), Image.Resampling.BOX))


def _atlas(model, noun):
    rows = model.classes[noun]
    masks, aspects = [], []
    for row in rows:
        key = str(row["annotation"])
        h, w = model.bank["c" + key].shape[:2]
        mask = np.unpackbits(model.bank["m" + key]).reshape(4 * h, 4 * w)
        region = Image.fromarray(mask).getbbox()
        if region is None:
            continue
        x, y, r, b = region
        masks.append(_outline(mask[y:b, x:r]))
        aspects.append((r - x) / (b - y))
    if not masks:
        raise ValueError(f"No silhouettes for {noun!r}")
    return np.stack(masks), np.array(aspects)


def _similarities(mask, atlas):
    shapes, aspects = atlas
    query = _outline(mask)
    overlap = np.maximum(
        np.minimum(shapes, query).sum((1, 2)),
        np.minimum(shapes, query[:, ::-1]).sum((1, 2)),
    )
    iou = overlap / (shapes.sum((1, 2)) + query.sum() - overlap)
    aspect = mask.shape[1] / mask.shape[0]
    similarity = iou * np.exp(-0.65 * np.abs(np.log(aspect / aspects)))
    return similarity


class Reference:
    """Specificity of a silhouette relative to other vocabulary entries."""

    def __init__(self, model):
        self.names = list(model.classes)
        masks, aspects = zip(*[_atlas(model, name) for name in self.names])
        self.start = np.cumsum([0] + [len(a) for a in aspects[:-1]])
        self.atlas = (np.concatenate(masks), np.concatenate(aspects))

    def evidence(self, mask, noun):
        scores = np.maximum.reduceat(_similarities(mask, self.atlas), self.start)
        i = self.names.index(noun)
        focus = float(scores[i])
        return focus, {
            "mean_match": float(scores.mean()),
            "best_label": self.names[int(scores.argmax())],
            "rank": 1 + int((scores > focus).sum()),
        }


def locate(rgb, color, noun, model, *, use_atlas=True, reference=None):
    """Return H×W float32 strengths and an inspectable, JSON-compatible trace.

    Source colors are keys of _HUES. The noun must exist in RegionModel.
    A zero map indicates that no eligible component was found. Scores rank
    hypotheses within this image and are not calibrated probabilities.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("expected nonempty H×W×3 uint8 RGB")
    if color not in _HUES or noun not in model.classes:
        raise ValueError("unknown color or object")
    strength = strength_map(rgb, color)
    h, w = strength.shape
    result = np.zeros_like(strength)
    trace = {"noun": noun, "color": color, "status": "no_candidate", "candidates": []}
    atlas = _atlas(model, noun) if use_atlas and reference is None else None
    # A small dilation groups neighboring pieces separated by narrow details.
    # Intersect with the original color support before scoring and editing.
    support = strength >= 0.20
    radius = min(12, round(0.008 * min(h, w)))
    groups = ndimage.maximum_filter(support, size=2 * radius + 1)
    components, _ = ndimage.label(groups, structure=np.ones((3, 3)))
    components[~support] = 0
    sizes = np.bincount(components.ravel())
    boxes = ndimage.find_objects(components)
    choices = []
    for i in np.argsort(-sizes[1:])[:32] + 1:
        area = int(sizes[i])
        if area < max(6, h * w * 0.00025) or area > h * w * 0.65:
            continue
        ys, xs = boxes[i - 1]
        x, y, r, b = xs.start, ys.start, xs.stop, ys.stop
        edges = sum((x == 0, y == 0, r == w, b == h))
        if edges >= 3:
            continue
        mask = components[ys, xs] == i
        confidence = float(strength[ys, xs][mask].mean())
        if confidence < 0.40:
            continue
        extra = {}
        if reference is not None:
            shape, extra = reference.evidence(mask, noun)
        else:
            shape = float(_similarities(mask, atlas).max()) if use_atlas else 0.0
        offset = math.hypot((x + r) / w - 1, (y + b) / h - 1)
        # Size saturates at 6% of the frame. A broad backdrop gets no
        # additional advantage for covering more of the photograph.
        size = min(1, math.sqrt(area / (0.06 * h * w)))
        score = (0.15 + shape) * (0.4 + 0.6 * size) * (0.5 + 0.5 * confidence)
        score *= math.exp(-0.55 * offset) * 0.65**edges
        if reference is not None:
            # Compare the same patch against every noun. Amplify shapes
            # matching this noun more closely than the typical class.
            score *= ((shape + 0.1) / (extra["mean_match"] + 0.1)) ** 2
        choices.append(
            (
                score,
                int(i),
                {
                    "box_xyxy": [x, y, r, b],
                    "pixels": area,
                    "match": shape,
                    "strength": confidence,
                    "score": score,
                    **extra,
                    "border_contacts": edges,
                },
            )
        )
    if choices:
        choices.sort(key=lambda c: c[0], reverse=True)
        selection = components == choices[0][1]
        result[selection] = strength[selection]
        trace.update(status="selected", candidates=[c[2] for c in choices])
    return result, trace
