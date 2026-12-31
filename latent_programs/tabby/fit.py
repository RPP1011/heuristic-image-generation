"""Estimate continuous shading and stroke coefficients on authored scene geometry."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .program import N, render, samples, shadow_field, terms, visibility
from .refine import glints, refine

OUT = Path("run/tabby")


def fit(p, ref):
    ids = visibility(p)
    cast = shadow_field(p, ids)
    for name, o, ij, xy in samples(p, ids):
        if "section" in o:
            continue
        if name == "leaves":
            glints(o, ref, xy, ref[ij])
        cols = terms(o, xy, ij, cast)
        x = np.stack(list(cols.values()), 1)
        y = ref[ij].astype(float)
        reg = np.array(
            [
                0.02
                if k == "base"
                else 1.2
                if k in ["across", "down"]
                else 3.2
                if k in ["bend_x", "bend_y", "twist"]
                else 1.75
                for k in cols
            ]
        )
        signs = o.pop("polarity", {})
        # Keep the measured marks dark or light even when they overlap.
        bias = np.zeros(len(cols))
        for i, k in enumerate(cols):
            if k in signs:
                weight = abs(x[:, i]).sum()
                reg[i] += 0.16 * weight
                bias[i] = signs[k] * (70 if k in ["lid", "lid_light"] else 39)
        A = x.T @ x + np.diag(reg)
        b = x.T @ y + (reg * bias)[:, None]
        weights = np.linalg.solve(A, b)
        for i, k in enumerate(cols):
            if k in signs:
                gain = (
                    1.55
                    if k
                    in [
                        "lid",
                        "corner",
                        "rim",
                        "crown",
                        "right_edge",
                        "nose_line_L",
                        "nose_line_R",
                    ]
                    else 1.22
                )
                if name == "back" and k.startswith("stripe"):
                    gain = 0.88
                if name in ["foreleg", "hindquarters"] and k.startswith(
                    ("leg_", "haunch_")
                ):
                    gain = 1.08
                if name == "cheeks" and k.startswith("brow_"):
                    gain = 1.65
                weights[i] *= gain
            if k.startswith("whisker") or k in ["specular", "gloss", "toe_bevel"]:
                weights[i] += 27.0
            if k in ["rim", "edge", "lower_rim"] and name in [
                "right_paw",
                "far_ear",
                "cheeks",
            ]:
                weights[i] += 32.0
            if k in ["ridge", "shine", "lit_arch"] and name == "back":
                weights[i] += 6.0
            if k in ["base"] and name == "below_window":
                weights[i] -= 9.0
        o["tone"] = {
            k: np.rint(w).astype(int).tolist()
            for k, w in zip(cols, weights, strict=True)
        }
    return p


def dump(p):
    def emit(x, level=0):
        direct = json.dumps(x, separators=(", ", ": "), allow_nan=False)
        if len(direct) <= 100 or not isinstance(x, dict):
            return direct
        pad = "  " * level
        return (
            "{\n"
            + ",\n".join(
                pad + "  " + json.dumps(k) + ": " + emit(v, level + 1)
                for k, v in x.items()
            )
            + "\n"
            + pad
            + "}"
        )

    return emit(p) + "\n"


def run():
    import argparse
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", default=Path("cache/one_to_one/check.jpg")
    )
    args = parser.parse_args()
    if (
        hashlib.sha256(args.source.read_bytes()).hexdigest()
        != "127ccaca24cba38e2b21dd8b0ee6cb60cc563482a6bf86c333ff01ac269f69a3"
    ):
        raise ValueError("This experiment fits the embedded tabby JPEG from Figure 3.")
    a = Image.open(args.source).convert("RGB")
    OUT.mkdir(exist_ok=True, parents=True)
    ref = np.asarray(a.resize((N, N), Image.Resampling.LANCZOS))
    geometry = json.loads(Path("tabby/geometry.json").read_text())
    p = fit(refine(geometry, ref), ref)
    out = OUT / "scene.json"
    out.write_text(dump(p))
    image = render(json.loads(out.read_text()))
    Image.fromarray(image).save(OUT / "tabby.png")
    print("bytes", out.stat().st_size)


if __name__ == "__main__":
    run()
