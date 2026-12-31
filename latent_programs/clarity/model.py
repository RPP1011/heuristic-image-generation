"""Alternative region model with a named, editable material policy."""

import numpy as np
from PIL import Image

from clarity.tint import recolor
from codec import render
from regions.model import RegionModel
from regions.palette import PALETTE
from regions.palette import recolor as global_tint


class Isolated(RegionModel):
    def __init__(self, original=False, surface=False):
        if original:
            super().__init__()
        else:
            super().__init__("run/isolated_atlas.json", "cache/clarity/isolated.npz")
        self.atlas = "original" if original else "isolated"
        self.surface = surface

    def compile(self, text, seed):
        p = super().compile(text, seed)
        p["atlas"] = self.atlas
        for layer in p["layers"]:
            layer["tint"] = "surface" if self.surface else "global"
        return p

    def codes(self, layer):
        key = str(layer["annotation"])
        grid = self.bank["c" + key]
        h, w = grid.shape[:2]
        mask = np.unpackbits(self.bank["m" + key]).reshape(4 * h, 4 * w)
        coverage = mask.reshape(h, 4, w, 4).mean((1, 3))
        painter = {"global": global_tint, "surface": recolor}[layer["tint"]]
        return painter(grid, coverage, layer["color"]), mask

    def tint_error(self, layer):
        if not layer["color"]:
            return None
        code, mask = self.codes(layer)
        h, w = code.shape[:2]
        weight = mask.reshape(h, 4, w, 4).mean((1, 3))
        color = np.average(code[..., :3].reshape(-1, 3), axis=0, weights=weight.ravel())
        return float(np.abs(color - PALETTE[layer["color"]]).mean())

    def decode_layer(self, layer):
        code, mask = self.codes(layer)
        rgb = np.rint(render(code[None], self.book)[0]).astype(np.uint8)
        patch = Image.fromarray(np.dstack((rgb, mask * 255)))
        return (
            patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if layer["flip"] else patch
        )
