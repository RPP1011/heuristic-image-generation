"""Development-only COCO and LVIS program model. No benchmark imports."""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from codec import render
from regions.language import _tokens
from regions.material import recolor
from regions.model import RegionModel


def surfaces(name):
    """Keep qualified names and also propose the bare form for unique senses."""
    label = name.replace("_", " ").lower()
    return {" ".join(_tokens(s)) for s in (label, re.sub(r"\([^)]*\)", "", label))} - {
        ""
    }


def dictionary(index, base):
    candidates = defaultdict(set)
    for label, record in index["support"].items():
        for synonym in [label, *record["synonyms"]]:
            for term in surfaces(synonym):
                candidates[term].add(label)
    aliases = {}
    ambiguous = {}
    for term, senses in sorted(candidates.items()):
        if len(senses) > 1:
            ambiguous[term] = sorted(senses)
            continue
        label = next(iter(senses))
        if term not in base and label in index["classes"]:
            aliases[term] = label
    return aliases, ambiguous


class Expanded(RegionModel):
    """Keep original COCO name priority and namespace all new appearance references."""

    def __init__(self):
        super().__init__()
        index = json.loads(Path("run/lvis_atlas.json").read_text())
        self.aliases, self.ambiguous = dictionary(index, self.classes)
        self.source = {}
        for name, rows in self.classes.items():
            for r in rows:
                self.source[r["annotation"]] = {
                    "dataset": "COCO",
                    "class": name,
                    "image": r["image"],
                }
        mapped = {}
        for label, rows in index["classes"].items():
            mapped[label] = []
            for r in rows:
                key = "lvis-" + str(r["annotation"])
                mapped[label].append({**r, "annotation": key})
                self.source[key] = {
                    "dataset": "LVIS",
                    "class": label,
                    "image": r["image"],
                    "sense": index["support"][label]["synset"],
                }
        for term, label in self.aliases.items():
            self.classes[term] = mapped[label]
        with np.load("cache/regions/lvis.npz") as archive:
            for key in archive.files:
                self.bank[key[0] + "lvis-" + key[1:]] = archive[key]

    def compile(self, text, seed):
        p = super().compile(text, seed)
        p["version"] = "expanded-1"
        for layer in p["layers"]:
            layer["source"] = self.source[layer["annotation"]].copy()
        return p

    def decode_layer(self, layer):
        key = str(layer["annotation"])
        grid = self.bank["c" + key]
        h, w = grid.shape[:2]
        mask = np.unpackbits(self.bank["m" + key]).reshape(4 * h, 4 * w)
        code = recolor(grid, mask.reshape(h, 4, w, 4).mean((1, 3)), layer["color"])
        pixels = np.rint(render(code[None], self.book)[0]).astype(np.uint8)
        plane = Image.fromarray(np.dstack((pixels, 255 * mask)))
        return (
            plane.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if layer["flip"] else plane
        )
