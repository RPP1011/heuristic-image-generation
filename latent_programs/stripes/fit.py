"""Apply the tabby fitter to a second scene with soft and outlined markings."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from tabby.fit import dump, fit
from tabby.program import N, S, render, signal, visibility
from tabby.refine import refine

from .bands import contour_bands

OUT = Path("run/stripes")
SOURCE = Path("cache/quality/75778.jpg")


def reference(src, size=N):
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != "ca177f890222288aeb677a4bc94ec0fcffb54cf6d26df69f0dc88810942fbd3d"
    ):
        raise ValueError("Expected the original COCO train2017 image 000000075778.jpg")
    a = Image.open(src).convert("RGB").crop((136, 0, 563, 427))
    return np.asarray(a.resize((size, size), Image.Resampling.LANCZOS))


def match_contrast(state, target, parts):
    """Restore contrast lost at narrow edges with one affine map per coat region."""
    field = signal(state, texture=False)
    owner = visibility(state)
    surfaces = state["surfaces"]
    for base in parts:
        names = [k for k in surfaces if k == base or k.startswith(base + "_band_")]
        owners = [i for i, k in enumerate(surfaces, 1) if k in names]
        # Exclude boundary pixels shared with other body parts or the field.
        mask = np.isin(owner, owners).reshape(256, S, 256, S).all((1, 3))
        if not mask.any():
            continue
        predicted = field[mask].mean(1)
        measured = target[mask].mean(1)
        gain = np.clip(measured.std() / max(predicted.std(), 1), 1, 1.65)
        shift = measured.mean() - gain * predicted.mean()
        for k in names:
            tone = surfaces[k]["tone"]
            for term, rgb in tone.items():
                offset = shift if term == "base" else 0
                tone[term] = np.rint(np.array(rgb) * gain + offset).astype(int).tolist()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE)
    source = parser.parse_args().source
    ref = reference(source)
    target = reference(source, 256)
    p = refine(json.loads(Path("stripes/geometry.json").read_text()), ref)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, png in [("soft", "soft"), ("scene", "zebra")]:
        state = deepcopy(p)
        if name == "scene":
            contour_bands(state, ref)
        parts = state.pop("striped")
        fit(state, ref)
        match_contrast(state, target, parts)
        path = OUT / (name + ".json")
        path.write_text(dump(state))
        Image.fromarray(render(json.loads(path.read_text()))).save(OUT / (png + ".png"))


if __name__ == "__main__":
    run()
