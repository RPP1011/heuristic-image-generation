"""Forward and reverse interventions, holding all other parent fields fixed."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from zipfile import ZipFile

import cv2
import numpy as np

from affinity.edits import png
from claims import paint
from discovery.geometry import decode, raster
from discovery.review import SET

from .scene import (
    LEVELS,
    PRIMARY,
    ROOT,
    SEED,
    color_test,
    mixed,
    planted,
    prompt,
    uncolored,
)


def footprints(z):
    bits = []
    for g in z["groups"][1:]:
        one = deepcopy(g)
        for p in one["parts"]:
            p.update(rgb=[31] * 3, gain=[0] * 3)
        m = raster(
            {"background": [0] * 3, "side": z["side"], "shared": {}, "groups": [one]}
        )[..., 0]
        bits.append(m)
    a, b = bits
    return (a >= 127.5) & (b < 127.5), b >= 127.5


def measure(image, reference, region, masks):
    err = np.abs(image.astype(float) - reference)
    centers = []
    margins = []
    for i, m in enumerate(masks):
        centers.append(float(np.where(m)[0].mean()) if m.any() else -1.0)
        margins.append(
            float((image[m, 2 * i].astype(float) - image[m, 2 - 2 * i]).mean())
            if m.any()
            else -255.0
        )
    counts = [int(x.sum()) for x in masks]
    gap = centers[1] - centers[0]
    return {
        "mae": float(err.mean()),
        "subject": float(err[region].mean()),
        "area": counts,
        "separation": gap,
        "margin": margins,
        "passes": min(counts) >= 256 and gap >= 32 and min(margins) > 32,
    }


def example(item):
    cv2.setNumThreads(1)
    w, seed = item
    full = w == PRIMARY and seed == SEED
    actual = paint.plan(prompt(w), seed)
    base = uncolored(w, seed)
    gold = planted(w)
    assert gold == mixed(w, base, "1111")
    assert actual == mixed(w, base, "0000")
    reference = decode(gold)
    region = np.logical_or(*footprints(gold))
    rows = {}
    pixels = {}
    masks = {}

    def add(name, z, geometry):
        if geometry not in masks:
            masks[geometry] = footprints(z)
        image = decode(z)
        pixels[name] = png(image)
        rows[name] = measure(image, reference, region, masks[geometry])
        if full:
            (ROOT / "states" / (name + ".json")).write_text(
                json.dumps(z, separators=(",", ":")) + "\n"
            )
            (ROOT / (name + ".png")).write_bytes(pixels[name])

    keys = (
        ["".join(v) for v in product("01", repeat=4)]
        if full
        else ["0000", "0001", "1110", "1111"]
    )
    for code in keys:
        add(code, mixed(w, base, code), code[1:3])
    if w == PRIMARY:
        for s, a in product([0, 1], repeat=2):
            z = color_test(w, base, s, a)
            if not s and not a:
                assert z == actual
            add("paint-" + str(s) + str(a), z, "00")
    return w, seed, rows, pixels


def run():
    (ROOT / "states").mkdir(exist_ok=True, parents=True)
    items = [(PRIMARY, s) for s in SET["seeds"]] + [
        (w, SEED) for w in list(SET["words"]) + list(SET["lessons"]) if w != PRIMARY
    ]
    rows = {}
    with ZipFile(ROOT / "renders.zip", "w") as z, ProcessPoolExecutor(2) as pool:
        for i, (w, s, stats, pictures) in enumerate(pool.map(example, items)):
            key = f"{w}-{s}"
            rows[key] = stats
            for name, p in pictures.items():
                z.writestr(key + "/" + name + ".png", p)
            if not i:
                for code, d in stats.items():
                    print(
                        code,
                        round(d["subject"], 1),
                        np.round(d["margin"], 1),
                        d["passes"],
                        flush=True,
                    )
            if i % 10 == 9:
                print(i + 1, flush=True)
    (ROOT / "scores.json").write_text(
        json.dumps({"switches": LEVELS, "examples": rows}, indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
