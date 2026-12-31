"""Use a frozen visual group to choose a background independently of foreground codes."""

import json
from copy import deepcopy

import numpy as np
from PIL import Image

from clarity.adjacent import Adjacent
from codec import render
from scenery.appearance import composite
from scenery.plates import BANK, INDEX
from scenery.words import _document


def place(layer, box):
    """Copy a training subject's approximate footprint and bottom center."""
    x, y, w, h = box
    wh = np.asarray(layer["size"])
    wh = wh / wh.max() * np.clip(max(w, h), 0.24, 0.45)
    center = np.clip([x + w / 2, y + h - wh[1] / 2], wh / 2 + 0.02, 0.98 - wh / 2)
    return {**layer, "size": wh.tolist(), "center": center.tolist()}


class SceneModel(Adjacent):
    def __init__(self):
        super().__init__()
        data = json.loads(INDEX.read_text())
        self.plates = data["plates"]
        self.terms = data["terms"]
        with np.load(BANK) as bank:
            self.backgrounds = dict(bank)

    def context(self, text):
        words = sorted(_document([text]) & self.terms.keys())
        if not words:
            return None
        scores = np.sum([self.terms[w] for w in words], axis=0)
        group = int(scores.argmax())
        return {
            "id": group,
            "terms": {w: self.terms[w][group] for w in words},
            "score": float(scores[group]),
        }

    def switch(self, program, group, choice=0, relocate=True):
        p = deepcopy(program)
        candidates = [k for k, v in self.plates.items() if v["context"] == group]
        if not candidates:
            raise ValueError("unknown visual group")
        key = candidates[choice % len(candidates)]
        p["scene"] = {"id": int(group), "photo": int(key), "amount": 1.0}
        if relocate and len(p["layers"]) == 1:
            p["layers"] = [place(p["layers"][0], self.plates[key]["box"])]
        return p

    def compile(self, text, seed=0):
        p = super().compile(text, seed)
        p["suggestion"] = self.context(text)
        if p["suggestion"] is not None:
            p = self.switch(p, p["suggestion"]["id"], seed)
        return p

    def backdrop(self, program):
        key = str(program["scene"]["photo"])
        n = program["resolution"]
        grid = self.backgrounds["c" + key]
        image = np.rint(render(grid[None], self.book)[0]).astype(np.uint8)
        return Image.fromarray(image).resize((n, n), Image.Resampling.BICUBIC)

    def draw(self, program):
        if "scene" not in program:
            return super().render(program), []
        image = self.backdrop(program)
        n = program["resolution"]
        trace = []
        for layer in program["layers"]:
            shape = [max(1, round(v * n)) for v in layer["size"]]
            xy = [round(v * n - t / 2) for v, t in zip(layer["center"], shape)]
            patch = self.decode_layer(layer).resize(shape, Image.Resampling.BICUBIC)
            image, entry = composite(image, patch, xy, program["scene"]["amount"])
            trace.append(entry)
        return image, trace

    def render(self, program):
        return self.draw(program)[0]
