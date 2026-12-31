"""Memory-based diagnostic. Uses private training grids at inference."""

import numpy as np
from PIL import Image

from fullscene import sky, surface
from fullscene.model import arrange, compose, context, decode
from regions.material import recolor
from relations.phrases import Reader
from relations.rules import Rules
from scenery.model import SceneModel


class Remix(SceneModel):
    def __init__(self):
        super().__init__()
        self.reader = Reader(self.classes)
        self.rules = Rules()
        self.params = dict(np.load("run/branch_affinity.npz"))

    def compile(self, text, seed=0):
        p = super().compile(text, seed)
        p.update(version="remix-1", text=text, lighting=0.6, resolution=384)
        scene = context(self.terms, text, seed)
        scene["keys"] = [
            key for key, r in self.plates.items() if r["context"] == scene["id"]
        ]
        p["scene"] = scene
        rng = np.random.default_rng(seed + 2181)
        for i, layer in enumerate(p["layers"]):
            layer["ratio"] = layer["size"][0] / layer["size"][1]
            others = [
                r["annotation"]
                for r in self.classes[layer["label"]]
                if r["annotation"] != layer["annotation"]
            ]
            layer["donor"] = int(rng.choice(others)) if others else layer["annotation"]
            layer["surface_seed"] = seed + 1009 * (i + 1) + 73
        p["edges"] = arrange(text, p["layers"], self.reader, self.rules, self.classes)
        return p

    def draw(self, p):
        s = p["scene"]
        grids = [self.backgrounds["c" + key] for key in s["keys"]]
        grid, info = sky.synthesize(grids, s["seed"])
        canvas = decode(grid, self.book).resize(
            (p["resolution"],) * 2, Image.Resampling.BICUBIC
        )
        patches = []
        trace = {"background": info, "subjects": []}
        for r in p["layers"]:
            g, m = self.codes({**r, "color": None})
            d, b = self.codes({**r, "color": None, "annotation": r["donor"]})
            new, detail = surface.synthesize(
                g, m, d, b, r["surface_seed"], self.book, self.params
            )
            trace["subjects"].append(detail)
            h, w = new.shape[:2]
            code = recolor(new, m.reshape(h, 4, w, 4).mean((1, 3)), r["color"])
            patch = decode(code, self.book)
            patch.putalpha(Image.fromarray(m * 255))
            patches.append(
                patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if r["flip"] else patch
            )
        return compose(p, canvas, patches), trace
