"""Apply independent material modifiers before drawing the same scene program."""

import json
import re
import warnings
from functools import lru_cache

import cv2
import numpy as np

from distinctive.data import ROOT as PREVIOUS
from distinctive.generate import plan as earlier
from quality.generate import main
from recurrence.generate import vocab

from .data import ROOT, WORDS


@lru_cache(maxsize=1)
def swatches():
    return json.loads((ROOT / "swatches.json").read_bytes())


def parse(prompt, known):
    # A relation is the sole token between the two noun phrases after removing articles.
    words = [
        w
        for w in re.findall("[a-z]+", prompt.lower())
        if w not in {"a", "an", "the", "of", "to"}
    ]

    def phrase(seq):
        if not 1 <= len(seq) <= 2 or seq[-1] not in known:
            return None
        if len(seq) == 1:
            return seq[-1], None
        modifier = "grey" if seq[0] == "gray" else seq[0]
        return (seq[-1], modifier) if modifier in WORDS else None

    standalone = phrase(words)
    if standalone:
        return [standalone], None
    for i, relation in enumerate(words):
        left = phrase(words[:i])
        right = phrase(words[i + 1 :])
        if left and right and relation not in known and relation not in WORDS:
            return [left, right], relation
    raise ValueError(
        "Use a known noun with an optional color, or two phrases with a spatial relation"
    )


def strip(prompt, lessons=True):
    pairs, rel = parse(prompt, vocab(PREVIOUS, lessons))
    words = [w for w, _ in pairs]
    return ((" " + rel + " ").join(words) if rel else words[0]), pairs


def material(group):
    """Estimate the center of the dominant surface in Lab space, preserving distinct markings."""
    parts = group["parts"]
    rgb = np.array([p["rgb"] for p in parts], "f") / 31
    lab = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2LAB)[0]
    opacity = np.array([p["opacity"] for p in parts], "f") / 31
    xy = np.array([[p["x"], p["y"]] for p in parts], "f")
    radius = (xy**2).sum(1)
    mass = opacity**2 * (0.45 + 0.55 * np.exp(-radius / 4800))
    # Find a dense mode from evenly spaced starting positions. A common color may
    # occur in separated regions. No part type or noun controls this choice.
    scale = np.float32([26, 17, 17])
    samples = lab[np.linspace(0, len(lab) - 1, min(len(lab), 24), dtype=int)]
    weights = np.exp(-0.5 * np.square((samples[:, None] - lab) / scale).sum(2))
    center = samples[np.argmax(weights @ mass)]
    for _ in range(3):
        d = np.square((lab - center) / scale).sum(1)
        center = np.average(lab, axis=0, weights=mass * (0.0001 + np.exp(-0.5 * d)))
    d = np.square((lab - center) / scale).sum(1)
    match = np.exp(-0.47 * d)
    keys = np.asarray(group["regions"])
    sums = np.bincount(keys, weights=opacity)
    support = np.bincount(keys, weights=opacity * match) / np.maximum(sums, 1e-6)
    value = np.clip(0.68 * match + 0.32 * support[keys], 0, 1)
    blend = np.clip((value - 0.09) / 0.60, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    return lab, center, blend


def paint(group, rgb, *, whole=False, selection=None):
    lab, center, blend = material(group)
    if selection is not None:
        center, blend = selection(lab, center)
    if whole:
        blend = np.ones_like(blend)
    target = cv2.cvtColor(np.array([[rgb]], "f") / 255, cv2.COLOR_RGB2LAB)[0, 0]
    # Preserve shading and fine variation. Only the occupied material receives pigment.
    destination = target + (lab - center) * np.float32([0.88, 0.29, 0.29])
    destination[:, 0] = np.clip(destination[:, 0], 3, 97)
    amount = 0.94 * blend[:, None]
    changed = (lab + (destination - lab) * amount).astype("f")
    color = (
        np.rint(31 * cv2.cvtColor(changed[None], cv2.COLOR_LAB2RGB)[0])
        .clip(0, 31)
        .astype(int)
    )
    count = 0
    for i, p in enumerate(group["parts"]):
        if blend[i] > 0 and color[i].tolist() != p["rgb"]:
            p["rgb"] = color[i].tolist()
            count += 1
    return count


def apply(z, pairs, *, whole=False, choose=None):
    for i, (group, (noun, modifier)) in enumerate(
        zip(z["groups"][1:], pairs, strict=True), 1
    ):
        if modifier:
            color = swatches()[noun][modifier]["rgb"]
            if color is None:
                warnings.warn(
                    f"No independent evidence for {modifier} on {noun}. Leaving the original material unchanged.",
                    stacklevel=2,
                )
            else:

                def pick(lab, center, i=i, group=group, noun=noun):
                    return choose(i, group, noun, lab, center)

                paint(group, color, whole=whole, selection=pick if choose else None)
    return z


def plan(prompt, seed=23, lessons=True, *, corrected=False, whole=False):
    name, pairs = strip(prompt, lessons)
    z = earlier(name, seed, lessons=lessons, corrected=corrected)
    return apply(z, pairs, whole=whole)


if __name__ == "__main__":
    main(plan)
