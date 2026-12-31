"""Measure sensitivity separately to support estimation and source membership."""

import io
import json
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from affinity.generate import ROOT as PRIOR
from affinity.generate import read_vocabulary
from contours.generate import draw
from contours.report import silhouette
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import LABELS, collect, galleries

from .fixed import ROOT
from .generate import ROOT as CURRENT
from .light import ROOT as LIGHT


@lru_cache(maxsize=1500)
def shape(root, word, i):
    state = read_vocabulary(root, True)[word][i][0]
    # Canonical silhouette discards translation, rotation and parent scale.
    return silhouette(
        {
            "parts": [
                {"x": int(4 * x), "y": int(4 * y), "opacity": 31}
                for y, x in np.argwhere(state[..., 7] >= 16)
            ]
        }
    )


def sensitivity():
    def distance(a, b):
        return float(1 - (a & b).sum() / (a | b).sum())

    measurements = {}
    terms = defaultdict(list)
    for key, (_, words, seed) in tasks().items():
        for j, word in enumerate(words[::2]):
            modes = read_vocabulary(PRIOR, True)[word]
            i, _ = draw(word, seed, words[: 2 * j : 2].count(word), modes)
            a, b, c = [shape(root, word, i) for root in (PRIOR, ROOT, CURRENT)]
            row = [distance(a, b), distance(b, c), distance(a, c)]
            measurements[f"{key}/{j}"] = [word, i, *row]
            terms[word].append(row)
    values = np.array([np.mean(v, 0) for v in terms.values()])
    assert len(terms) == 80 and len(measurements) == 720
    print("distance by word", interval(values))
    return {
        "columns": ["word", "mode", "support_only", "regroup", "combined"],
        "mean": interval(values),
        "differences": interval(values[:, 1] - values[:, 0]),
        "values": measurements,
    }


def native():
    result = Image.new("RGB", (1096, 6 * 295 + 104), "#f4f2ec")

    def put(x, y, msg, size):
        ImageDraw.Draw(result).text(
            (x, y), msg, fill="#123933", font=ImageFont.load_default(size=size)
        )

    put(
        18,
        12,
        "Where does a different shape come from?    /    First six frozen scenes",
        24,
    )
    with ExitStack() as stack:
        arcs = [
            stack.enter_context(zipfile.ZipFile(p / "images.zip"))
            for p in (PRIOR, ROOT, CURRENT, LIGHT)
        ]
        for j, caption in enumerate(
            [
                "Previous",
                "Hold sources fixed",
                "Recompute groups",
                "Add learned lighting",
            ]
        ):
            put(18 + 266 * j, 52, caption, 17)
        for i, (key, (_, w, s)) in enumerate(list(tasks().items())[:6]):
            put(18, 85 + 295 * i, f"{key}    /    {' '.join(w)}    /    {s}", 16)
            for j, arc in enumerate(arcs):
                result.paste(
                    Image.open(io.BytesIO(arc.read(key + ".png"))),
                    (18 + 266 * j, 110 + 295 * i),
                )
    result.save(ROOT / "native.png")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    native()
    report = {
        "sensitivity": sensitivity(),
        "fields": LABELS,
        "versus_prior": collect(ROOT, PRIOR),
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, PRIOR)
