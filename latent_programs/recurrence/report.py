"""Full image and normalized shape comparisons on the unchanged schedule."""

import io
import itertools
import json
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from discovery.hidden import interval
from discovery.review import SET, tasks
from quality.report import LABELS, collect, galleries
from referents import generate as original
from seams.gallery import compare
from seams.report import changes

from . import fixed, generate
from .data import ROOT
from .studio import MODELS

CAPTIONS = ["Previous", "Change outlines", "Also regroup"]


def membership():
    results = {}
    for phase in ("base", "lessons"):
        a, b, c = [
            json.loads((m.ROOT / (phase + "-sources.json")).read_text())
            for m in [original, fixed, generate]
        ]
        values = {}
        for word in a:
            rows = []
            for prior, same, new in zip(a[word], b[word], c[word], strict=True):
                assert all(prior[k] == same[k] for k in ["sources", "mirror"])
                rows.append(
                    [
                        len(set(same["sources"]) & set(new["sources"])) / 3.0,
                        float(same["sources"][0] == new["sources"][0]),
                    ]
                )
            values[word] = np.mean(rows, axis=0).tolist()
        results[phase] = {
            "fields": ["shared", "same_first"],
            "summary": interval(np.array(list(values.values()))),
            "terms": values,
        }
    (ROOT / "membership.json").write_text(json.dumps(results, indent=1) + "\n")


def pairs(root=ROOT, models=MODELS, labels=CAPTIONS, title="Local structure"):
    index = {(tuple(t), s): key for key, (_, t, s) in tasks().items()}
    image = Image.new("RGB", (1652, 1850), "#f4f2ec")
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size):
        draw.text((x, y), s, font=ImageFont.load_default(size=size), fill="#123933")

    text(18, 12, f"{title}    /    First six pairs in both directions", 27)
    with ExitStack() as stack:
        arcs = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in models]
        for col in range(2):
            for j, label in enumerate(labels):
                text(18 + 816 * col + 266 * j, 52, label, 18)
        for i, (a, r, b, s) in enumerate(SET["pairs"][:12]):
            x = 18 + 816 * (i % 2)
            y = 84 + 294 * (i // 2)
            key = index[(a, r, b), s]
            text(x, y, f"{key}    /    {a} {r} {b}    /    {s}", 16)
            for j, arc in enumerate(arcs):
                image.paste(
                    Image.open(io.BytesIO(arc.read(key + ".png"))),
                    (x + 266 * j, y + 23),
                )
    image.save(root / "reversals.png")


def main():
    cv2.setNumThreads(1)
    membership()
    compare(
        "Learning local structure   /   First six scenes",
        [m.ROOT for m in MODELS],
        CAPTIONS,
        ROOT,
    )
    pairs()
    for previous, model in itertools.pairwise(MODELS):
        parent = original if model == fixed else fixed
        report = {
            "fields": LABELS,
            "groups": collect(model.ROOT, previous.ROOT),
            "outline": changes(parent, model),
        }
        if model == generate:
            report["versus_original"] = changes(original, model)
        (model.ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        print(model.ROOT, report["outline"]["mean"], flush=True)
        galleries(model.ROOT, previous.ROOT)


if __name__ == "__main__":
    main()
