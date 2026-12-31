"""A common scene, a manually specified composition, and site-level feedback tests."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image

from discovery.hidden import interval
from pigments.report import label, sheet

from .code import decode
from .data import ROOT
from .field import infer, quantize, solve, statistics
from .generate import constraints
from .joint import vocabulary
from .manual import written
from .trials import encode_png, save


def evaluate(word):
    cv2.setNumThreads(1)
    p, meta = constraints(f"a red {word} above a blue {word}", 1049)
    direct = written(word)
    lower = deepcopy(p)
    lower["nodes"][1]["points"] = direct["nodes"][1]["points"]
    moved = deepcopy(p)
    g = moved["nodes"][1]
    counts = np.bincount(np.array(g["points"])[:, 2])
    rid = int(counts.argmax())
    for a in g["points"]:
        if a[2] == rid:
            a[0] += 12
    x, h = solve(p)
    longer, _ = solve(p, steps=64)
    ablated, _ = solve(p, feedback=False)
    less = deepcopy(p)
    less["nodes"].pop()
    _, h2 = solve(less)
    brighter = deepcopy(p)
    brighter["ambient"] = np.minimum(
        31 * 256, np.array(p["ambient"]) + 4 * 256
    ).tolist()
    lit, _ = solve(brighter)
    sites = statistics(p["nodes"])[0][..., 0] > 0
    z = {"tokens": quantize(x)}
    a = decode(z)
    images = [a, *[decode(infer(item)) for item in (lower, direct, moved)]]
    values = [
        abs(h - h2).mean(),
        abs(x[sites] - lit[sites]).mean(),
        abs(x[~sites] - ablated[~sites]).mean(),
        abs(x - longer).max(),
        (quantize(x) != quantize(longer)).any(2).sum(),
        (a != images[3]).any(2).sum(),
    ]
    row = {
        "word": word,
        "poses": [v["pose"] for v in meta["entities"]],
        "region": rid,
        "values": np.array(values).tolist(),
    }
    return row, [encode_png(pic) for pic in images]


def run():
    names = sorted(vocabulary())
    tags = ["ordinary", "lower", "written", "move"]
    rows = []
    with (
        ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool,
        ZipFile(ROOT / "edits.zip", "w") as z,
    ):
        for row, pics in pool.map(evaluate, names, chunksize=2):
            rows.append(row)
            for tag, img in zip(tags, pics, strict=True):
                z.writestr(ZipInfo(row["word"] + "-" + tag + ".png"), img)
    values = np.stack([r["values"] for r in rows])
    record = {
        "columns": [
            "ambient_response_remove_second",
            "occupied_response_brighten",
            "free_response_feedback",
            "max_solver_shift",
            "tokens_changed_64",
            "region_edit_pixels",
        ],
        "rows": rows,
        "means": interval(values),
        "count_nonzero": (values > 0).sum(0).tolist(),
        "max": values.max(0).tolist(),
    }
    save(ROOT, "interventions", record)
    print(record["means"], record["count_nonzero"], record["max"], flush=True)
    import io

    page, pen = sheet(
        1148,
        698,
        "Writing constraints by hand",
        "Two prior counterexamples at seed 1049. The same pose choice helps one and hurts the other.",
    )
    with ZipFile(ROOT / "edits.zip") as arc:
        for j, title in enumerate(
            [
                "From text",
                "Replace lower points",
                "Handwritten program",
                "Move a linked region",
            ]
        ):
            label(pen, 24 + j * 281, 80, title, 16, True)
        for i, w in enumerate(["zebra", "bird"]):
            y = 112 + 290 * i
            label(pen, 24, y, f"A red {w} above a blue {w}.", 14, True)
            for j, tag in enumerate(tags):
                page.paste(
                    Image.open(io.BytesIO(arc.read(w + "-" + tag + ".png"))),
                    (24 + j * 281, y + 23),
                )
    page.save(ROOT / "manual.png")


if __name__ == "__main__":
    run()
