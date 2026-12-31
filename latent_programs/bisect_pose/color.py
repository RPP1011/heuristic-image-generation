"""Dissect the two color failures and test an opt-in change to material assignment."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from zipfile import ZipFile

import cv2
import numpy as np

from affinity.edits import png
from discovery.geometry import decode
from discovery.review import SET
from pigments.generate import material, paint, swatches

from .probe import footprints, measure
from .scene import ROOT, SEED, color_test, uncolored


def lift(word, base, planned):
    z = deepcopy(planned)
    log = []
    for i, name in enumerate(["red", "blue"]):
        g = base["groups"][i + 1]
        target = z["groups"][i + 1]
        old = np.array([p["rgb"] for p in g["parts"]])
        rgb = np.array([p["rgb"] for p in target["parts"]])
        weights = np.square([p["opacity"] for p in g["parts"]])
        direction = rgb[:, 2 * i] - rgb[:, 2 - 2 * i]
        contrast = float(np.average(direction, weights=weights) * 255 / 31)
        _, center, blend = material(g)
        if contrast < 48:
            target = z["groups"][i + 1] = deepcopy(g)
            paint(
                target,
                swatches()[word][name]["rgb"],
                selection=lambda *_, center=center, blend=blend: (
                    center,
                    np.maximum(blend, 0.5),
                ),
            )
        new = np.array([p["rgb"] for p in target["parts"]])
        changed = (new != rgb).any(1)
        log.append(
            {
                "predicted": contrast,
                "changed": int(changed.sum()),
                "previously_untouched": int((changed & (rgb == old).all(1)).sum()),
                "total": len(old),
                "blend": float(np.average(blend, weights=weights)),
                "unpainted": float(np.average(blend == 0, weights=weights)),
            }
        )
    return z, log


def experiment(pair):
    cv2.setNumThreads(1)
    w, s = pair
    key = f"{w}-{s}"
    base = uncolored(w, s)
    variants = {
        f"paint-{x}{y}": color_test(w, base, x, y) for x, y in product([0, 1], repeat=2)
    }
    default = variants["paint-00"]
    variants["lift"], log = lift(w, base, default)
    masks = footprints(base)
    image = decode(default)
    rows, pixels = {}, {}
    for name, z in variants.items():
        out = image if z == default else decode(z)
        rows[name] = measure(out, image, np.logical_or(*masks), masks)
        if name == "paint-00" or z != default:
            pixels[name] = png(out)
        if s == SEED and w in {"frisbee", "laptop"}:
            (ROOT / "states" / (w + "-" + name + ".json")).write_text(
                json.dumps(z, separators=(",", ":")) + "\n"
            )
    return key, {"assignment": log, "results": rows}, pixels


def run():
    words = list(SET["words"]) + list(SET["lessons"])
    rows = {}
    with ZipFile(ROOT / "colors.zip", "w") as f, ProcessPoolExecutor(2) as pool:
        for i, (key, stats, pictures) in enumerate(
            pool.map(experiment, product(words, SET["seeds"]))
        ):
            rows[key] = stats
            for name, picture in pictures.items():
                f.writestr(key + "/" + name + ".png", picture)
            if i % 20 == 19:
                print(i + 1, flush=True)
    (ROOT / "color.json").write_text(json.dumps(rows, indent=1) + "\n")
    for seeds in [SET["seeds"][:1], SET["seeds"][1:]]:
        group = [rows[f"{w}-{s}"] for w, s in product(words, seeds)]
        for k in group[0]["results"]:
            print(seeds, k, sum(v["results"][k]["passes"] for v in group), len(group))


if __name__ == "__main__":
    run()
