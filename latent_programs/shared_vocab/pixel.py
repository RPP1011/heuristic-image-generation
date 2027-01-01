"""Trace a single output pixel without reading photo evidence or saved tokens."""

import numpy as np

from codec import GAIN, encode, rgb
from confluence.code import book, decode
from tabby.program import S, signal


class PixelProbe:
    def __init__(self, report, x, y):
        self.scene = report["scene"]
        self.owners = {root: e for e in report["entities"] for root in e["roots"]}
        self.surfaces = list(self.scene["surfaces"])
        self.samples = {
            (S * y + j, S * x + i): {"weight": 1 / (S * S), "hidden": []}
            for j in range(S)
            for i in range(S)
        }

    def layer(self, index, ids):
        # Actual depth writes, including occluded surfaces. No second rasterizer.
        for ij, sample in self.samples.items():
            if ids[ij] == index:
                if "owner" in sample:
                    sample["hidden"].append(sample["owner"])
                sample["owner"] = self.surfaces[index - 1]

    def material(self, name, obj, ij, values, columns):
        for (y, x), sample in self.samples.items():
            if sample["owner"] != name:
                continue
            idx = int(np.flatnonzero((ij[0] == y) & (ij[1] == x))[0])
            sample["at"] = [(x + 0.5) / S, (y + 0.5) / S]
            sample["controls"] = []
            group = obj["parent"]
            while group:
                if group in self.owners:
                    e = self.owners[group]
                    sample["controls"].append(
                        {
                            "entity": e["name"],
                            "id": e["id"],
                            "path": e["path"],
                            "effect": "geometry and material"
                            if not sample["controls"]
                            else "parent transform",
                        }
                    )
                group = self.scene["groups"][group].get("parent")
            sample["terms"] = {}
            if columns is not None:
                for key, column in columns.items():
                    term = column[idx] * np.asarray(obj["tone"][key], float)
                    if np.any(term):
                        sample["terms"][key] = term.tolist()
                if "shadow_from" in obj:
                    sample["shadow_from"] = obj["shadow_from"]
            rest = values[idx] - sum(map(np.array, sample["terms"].values()))
            if np.any(np.abs(rest) > 1e-6):
                sample["terms"][
                    "section" if columns is None else "pattern_and_grain"
                ] = rest.tolist()
            sample["rgb"] = values[idx].clip(0, 255).tolist()


def trace_pixel(report, x, y):
    if not (0 <= x < 256 and 0 <= y < 256):
        raise ValueError("Output pixel outside the 256-square view")
    probe = PixelProbe(report, x, y)
    field = signal(report["scene"], probe=probe)
    code = encode(field[None], book())[0]
    token = code[y // 4, x // 4]
    pattern, gain = map(int, token[3:])
    visible = {}
    for sample in probe.samples.values():
        owner = sample["owner"]
        controls = sample["controls"]
        row = visible.setdefault(
            owner,
            {
                "surface": owner,
                "entity": controls[0]["entity"] if controls else None,
                "parents": [item["entity"] for item in controls[1:]],
                "coverage": 0.0,
            },
        )
        row["coverage"] += sample["weight"]
    return {
        "pixel": [x, y],
        "visible_contributions": list(visible.values()),
        "samples": list(probe.samples.values()),
        "direct_rgb": field[y, x].tolist(),
        "codec": {
            "block": [x // 4, y // 4],
            "token": token.tolist(),
            "base_rgb": rgb(token[:3]).tolist(),
            "detail": float(book()[pattern, (y % 4) * 4 + x % 4] * GAIN[gain]),
        },
        "decoded_rgb": decode({"tokens": code.tolist()})[y, x].tolist(),
    }
