"""Show every scene, including failures. Keep trials in the original order."""

import io
import itertools
import json
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
from PIL import Image

from discovery.review import SET, tasks
from distinctive.lessons import run as lessons
from pigments.report import label, sheet
from quality.report import LABELS, collect, galleries
from recurrence.report import pairs
from seams.gallery import compare
from seams.report import changes

from .data import ROOT
from .studio import MODELS, TITLES


def overview(arcs, inputs, title, k):
    n = 156
    page, pen = sheet(
        1040,
        80 + 8 * 200,
        title,
        "Each triplet runs left to right   /   Previous, bounded mesh with the same photos, bounded mesh with new groups.",
    )
    for j, (key, text) in enumerate(inputs):
        x = 24 + 508 * (j % 2)
        y = 82 + 200 * (j // 2)
        label(pen, x, y, text, 15, True)
        for i, arc in enumerate(arcs):
            p = Image.open(io.BytesIO(arc.read(key + ".png")))
            page.paste(
                p.resize((n, n), Image.Resampling.LANCZOS), (x + (n + 5) * i, y + 23)
            )
    page.save(ROOT / f"subjects-{k}.png")


def run():
    cv2.setNumThreads(1)
    title = "One subject from three observations"
    compare(title + "   /   First six scenes", [m.ROOT for m in MODELS], TITLES, ROOT)
    pairs(ROOT, MODELS, TITLES, title)
    out = {}
    for old, new in itertools.pairwise(MODELS):
        out[str(new.ROOT)] = {
            "fields": LABELS,
            "groups": collect(new.ROOT, old.ROOT),
            "outline": changes(old, new),
        }
        galleries(new.ROOT, old.ROOT)
    (ROOT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    ids = {(tuple(t), s): key for key, (_, t, s) in tasks().items()}
    seed = SET["seeds"][0]
    items = [(ids[(w,), seed], w) for w in SET["words"] + list(SET["lessons"])]
    with ExitStack() as stack:
        arcs = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in MODELS]
        for i in range(5):
            heading = (
                f"Original terms   /   {i + 1} of 4" if i != 4 else "All 16 new terms"
            )
            overview(
                arcs, items[i * 16 : (i + 1) * 16], heading + f"    •    Seed {seed}", i
            )
    lessons(folder=ROOT, title=title)


if __name__ == "__main__":
    run()
