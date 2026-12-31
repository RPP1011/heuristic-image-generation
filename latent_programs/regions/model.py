"""Compile text to explicit references, transforms and colors. No evaluator imports."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from codec import render
from regions.language import parse
from regions.palette import recolor


def layout(ratios, relation):
    """Find the regular grid with most usable area, respecting the first pair."""
    n = len(ratios)
    if not n:
        return []
    if n == 2 and relation:
        nx = 2 if relation in ("left", "right") else 1
    else:

        def utility(cols):
            rows = math.ceil(n / cols)
            return sum(min(1 / cols, r / rows) ** 2 / r for r in ratios)

        nx = max(range(1, n + 1), key=utility)
    ny = math.ceil(n / nx)
    out = []
    for i in range(n):
        j = 1 - i if n == 2 and relation in ("right", "below") else i
        row, col = divmod(j, nx)
        width = min(nx, n - row * nx)
        out.append(
            ((col + 0.5 + (nx - width) / 2) / nx, (row + 0.5) / ny, 1 / nx, 1 / ny)
        )
    return out


class RegionModel:
    def __init__(
        self,
        atlas="run/region_atlas.json",
        bank="cache/regions/bank.npz",
        book="run/book.npy",
    ):
        self.classes = json.loads(Path(atlas).read_text())["classes"]
        self.book = np.load(book)
        with np.load(bank) as source:
            self.bank = dict(source)

    def compile(self, text, seed):
        rng = np.random.default_rng(seed)
        parsed = parse(text, self.classes)
        layers = []
        for obj in parsed["objects"]:
            rows = self.classes[obj["label"]]
            available = []
            for _ in range(min(64 - len(layers), obj["count"])):
                if not available:
                    available = rows.copy()
                weights = np.array([r["mass"] * r["quality"] for r in available])
                r = available.pop(rng.choice(len(weights), p=weights / weights.sum()))
                layers.append(
                    {
                        "label": obj["label"],
                        "annotation": r["annotation"],
                        "color": obj["color"],
                        "flip": bool(rng.integers(2)),
                    }
                )
        ratios = []
        for layer in layers:
            h, w = self.bank["c" + str(layer["annotation"])].shape[:2]
            ratios.append(w / h)
        for layer, r, (x, y, w, h) in zip(
            layers, ratios, layout(ratios, parsed["relation"])
        ):
            height = min(w / r, h) * rng.uniform(0.77, 0.88)
            layer.update(
                center=[
                    round(x + w * rng.uniform(-0.02, 0.02), 6),
                    round(y + h * rng.uniform(-0.02, 0.02), 6),
                ],
                size=[round(height * r, 6), round(height, 6)],
            )
        return {
            "version": 1,
            "seed": int(seed),
            "resolution": 1024,
            "background": int(rng.integers(195, 228)),
            "layers": layers,
        }

    def decode_layer(self, layer):
        key = str(layer["annotation"])
        grid = self.bank["c" + key]
        h, w = grid.shape[:2]
        mask = np.unpackbits(self.bank["m" + key]).reshape(4 * h, 4 * w)
        alpha = mask.reshape(h, 4, w, 4).mean((1, 3))
        code = recolor(grid, alpha, layer["color"])
        pixels = np.rint(render(code[None], self.book)[0]).astype(np.uint8)
        plane = Image.fromarray(np.dstack((pixels, 255 * mask)))
        return (
            plane.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if layer["flip"] else plane
        )

    def render(self, program):
        n = program["resolution"]
        v = program["background"]
        backdrop = np.array(
            [[v - 9, v + 7, v - 16], [v + 8, v + 24, v + 6], [v - 19, v + 1, v - 12]],
            np.uint8,
        )
        canvas = (
            Image.fromarray(backdrop)
            .resize((n, n), Image.Resampling.BICUBIC)
            .convert("RGB")
        )
        for layer in program["layers"]:
            w, h = [max(1, round(t * n)) for t in layer["size"]]
            x, y = [round(t * n - d / 2) for t, d in zip(layer["center"], (w, h))]
            rgba = self.decode_layer(layer)
            # Soft cast shadow on the plane, computed at reduced resolution.
            a = rgba.getchannel("A").resize((max(1, w // 8), max(1, h // 8)))
            shadow = Image.new("L", (a.width + 20, a.height + 20))
            shadow.paste(a, (10, 10))
            shadow = shadow.filter(ImageFilter.GaussianBlur(2)).point(
                lambda t: t * 0.19
            )
            canvas.paste(
                (28, 29, 33),
                (x - 72, y - 66, x + w + 88, y + h + 94),
                shadow.resize((w + 160, h + 160)),
            )
            patch = rgba.resize((w, h), Image.Resampling.BICUBIC)
            canvas.paste(patch, (x, y), patch)
        return canvas

    def generate(self, text, seed=0):
        program = self.compile(text, seed)
        return self.render(program), program
