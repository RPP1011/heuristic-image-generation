"""Generate complete scenes from aggregate weights, without the region or plate banks."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import idctn
from scipy.ndimage import zoom

from codec import render
from fullscene.shapes import sample
from regions.language import parse
from regions.material import recolor
from regions.model import layout
from relations.layout import solve
from relations.model import connection
from relations.phrases import Reader
from relations.rules import Rules
from scenery.appearance import composite
from scenery.words import _document


def context(terms, text, seed):
    words = sorted(_document([text]) & terms.keys())
    group = (
        int(np.sum([terms[t] for t in words], axis=0).argmax()) if words else seed % 24
    )
    return {"id": group, "terms": {t: terms[t][group] for t in words}, "seed": seed}


def texture(weights, family, shape, seed, strength):
    rng = np.random.default_rng(seed)
    power = np.expm1(weights["power"][family].astype(float) / 32)
    # Sample new frequency coefficients. No spatial phase or reference patches are available.
    field = idctn(rng.normal(size=power.shape) * power, norm="ortho")
    scale = np.array(shape) / np.array(field.shape)
    color = weights["color"][family].astype(float) / 8
    light = zoom(color + strength * field[..., None], (*scale, 1), order=1)
    gain = zoom(weights["gain"][family].astype(float) / 8, scale, order=1)
    freq = weights["freq"][family].astype(float) + 0.01
    atom = rng.choice(weights["ids"][family], size=shape, p=freq / freq.sum())
    amplitude = np.rint((gain + rng.normal(0, 1, shape)) * strength).clip(0, 15)
    return np.dstack([np.rint(light).clip(0, 31), atom, amplitude]).astype(np.uint8)


def compose(program, canvas, patches):
    n = program["resolution"]
    for layer, patch in zip(program["layers"], patches, strict=True):
        wh = [max(1, round(n * v)) for v in layer["size"]]
        pos = [round(n * c - d / 2) for c, d in zip(layer["center"], wh, strict=True)]
        patch = patch.resize(wh, Image.Resampling.LANCZOS)
        canvas, _ = composite(canvas, patch, pos, amount=program["lighting"])
    return canvas


def arrange(text, layers, reader, rules, classes):
    if not layers:
        return []
    ratios = [r["ratio"] for r in layers]
    relation = parse(text, classes)["relation"]
    for layer, r, (x, y, w, h) in zip(
        layers, ratios, layout(ratios, relation), strict=True
    ):
        height = min(w / r, h) * 0.72
        layer.update(center=[x, y], size=[height * r, height])
    labels, links = reader.read(text)
    edges = []
    if labels == [r["label"] for r in layers]:
        for link in links:
            if link["bridge"] or link["hard"]:
                edges.append(connection(link, layers, rules))
    layers[:] = solve(layers, edges)
    # Fit the composition as a unit to reserve visible space for the generated context.
    xy = np.array([r["center"] for r in layers])
    wh = np.array([r["size"] for r in layers])
    lo = (xy - wh / 2).min(0)
    hi = (xy + wh / 2).max(0)
    factor = (0.56 if len(layers) == 1 else 0.81) / (hi - lo).max()
    for layer, pt, s in zip(layers, xy, wh, strict=True):
        layer.update(
            center=((pt - (lo + hi) / 2) * factor + [0.5, 0.565]).tolist(),
            size=(s * factor).tolist(),
        )
    return edges


def decode(grid, book):
    return Image.fromarray(np.rint(render(grid[None], book)[0]).astype(np.uint8))


class Generator:
    def __init__(self):
        self.book = np.load("run/book.npy")
        self.weights = {}
        with np.load("run/fullscene.npz") as f:
            for key in f.files:
                name, field = key.split("/")
                self.weights.setdefault(name, {})[field] = f[key]
        self.classes = sorted(k for k in self.weights if not k.startswith("context"))
        self.terms = json.loads(Path("run/fullscene_terms.json").read_text())
        self.reader = Reader(self.classes)
        self.rules = Rules()

    def compile(self, text, seed=0):
        scene = context(self.terms, text, seed)
        counts = self.weights["context" + str(scene["id"])]["counts"]
        scene["family"] = int(
            np.random.default_rng(seed).choice(len(counts), p=counts / counts.sum())
        )
        layers = []
        for obj in parse(text, self.classes)["objects"]:
            for _ in range(min(64 - len(layers), obj["count"])):
                key = seed + 1009 * (1 + len(layers))
                mask, trace = sample(self.weights[obj["label"]], key)
                layers.append(
                    {
                        "label": obj["label"],
                        "color": obj["color"],
                        "shape": trace,
                        "surface_seed": key + 73,
                        "ratio": mask.shape[1] / mask.shape[0],
                    }
                )
        edges = arrange(text, layers, self.reader, self.rules, self.classes)
        return {
            "version": "pooled-1",
            "text": text,
            "seed": seed,
            "resolution": 384,
            "scene": scene,
            "layers": layers,
            "edges": edges,
            "lighting": 0.6,
        }

    def backdrop(self, p):
        s = p["scene"]
        w = self.weights["context" + str(s["id"])]
        grid = texture(w, s["family"], (64, 64), s["seed"] + 267, 0.43)
        return decode(grid, self.book).resize(
            (p["resolution"],) * 2, Image.Resampling.BICUBIC
        )

    def patch(self, layer):
        w = self.weights[layer["label"]]
        ctrl = layer["shape"]
        mask, _ = sample(w, ctrl["seed"], controls=ctrl)
        h, b = [max(1, round(v / 4)) for v in mask.shape]
        grid = texture(w, ctrl["family"], (h, b), layer["surface_seed"], 0.62)
        if ctrl["flip"]:
            grid = grid[:, ::-1].copy()
        alpha = Image.fromarray(mask * 255).resize(
            (b * 4, h * 4), Image.Resampling.LANCZOS
        )
        cover = np.asarray(alpha).reshape(h, 4, b, 4).mean((1, 3)) / 255
        code = recolor(grid, cover, layer["color"])
        patch = decode(code, self.book)
        patch.putalpha(alpha)
        return patch

    def render(self, p):
        return compose(p, self.backdrop(p), [self.patch(r) for r in p["layers"]])

    def generate(self, text, seed=0):
        p = self.compile(text, seed)
        return self.render(p), p
