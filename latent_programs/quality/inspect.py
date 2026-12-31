"""Build an offline state inspector for the whole unselected suite."""

import base64
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2

from discovery.geometry import basis, examples

from .generate import plan
from .restore import table


def compact(item, planner=plan):
    key, (kind, terms, seed) = item
    cv2.setNumThreads(1)
    prompt = " ".join(terms)
    z = planner(prompt, seed)
    for g in z["groups"]:
        g["parts"] = [
            [
                p["type"],
                p["x"],
                p["y"],
                p["width"],
                p["height"],
                p["angle"],
                *p["rgb"],
                *p["gain"],
                p["opacity"],
            ]
            for p in g["parts"]
        ]
    data = json.dumps(z, separators=(",", ":")).encode()
    return [
        key,
        kind,
        prompt,
        seed,
        base64.b64encode(gzip.compress(data, compresslevel=3, mtime=0)).decode(),
    ]


def frozen_rows(planner):
    from discovery.review import SET, tasks

    jobs = tasks()

    def order(item):
        key, (kind, terms, seed) = item
        return (
            ["base", "novel", "pair"].index(kind),
            terms[0] if kind != "pair" else seed,
            SET["seeds"].index(seed) if kind != "pair" else terms[1],
            key,
        )

    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(
            pool.map(
                partial(compact, planner=planner),
                sorted(jobs.items(), key=order),
                chunksize=4,
            )
        )


def export(planner=plan, folder=Path("cache/quality"), *, rows=None):
    page = Path("discovery/editor.html").read_text()
    bank, book = basis()
    if rows is None:
        rows = frozen_rows(planner)
    payload = {
        "cases": examples(),
        "bank": bank.ravel().tolist(),
        "book": book.ravel().tolist(),
        "language": rows,
    }
    studio = Path("assemblies/studio.html").read_text()
    tile = studio[
        studio.index(" const rgba=") : studio.index("let state,uri;")
    ].replace("192", "side")
    tile = tile.replace(
        "new ImageData(rgba,side,side)",
        "new ImageData(correct(rgba,side,scene.readout),side,side)",
    )
    assert "correct(rgba," in tile
    page = page.replace(
        "function draw(){",
        """function draw(){
 $('correction').checked=z.readout==='phase5';""",
    ).replace(
        '<output id="diff">',
        '<label class="row"><input type="checkbox" id="correction">Apply learned boundary filter</label><output id="diff">',
    )
    logic = (
        "const filters="
        + json.dumps(table().tolist(), separators=(",", ":"))
        + ";\n"
        + Path("quality/filter.js").read_text()
        + Path("quality/inspect.js").read_text()
    )
    page = (
        page[: page.index('<form id="textform"')]
        + """<div class="row"><button id="prev" aria-label="Previous scene">‹</button>
    <select id="trial" aria-label="Frozen prompt and seed"></select>
    <button id="next" aria-label="Next scene">›</button></div>
    <small id="number"></small>
    <small>Group 1 is the background. Group 2 is the first subject. A second subject uses group 3. Switching scenes resets edits.</small>
    """
        + page[page.index('<div class="row"><label for="case"') :]
    )
    page = page.replace("Available words", "About this study").replace(
        '<small id="vocab" style="overflow:auto;max-height:155px;word-spacing:6px"></small>',
        "<small>All 520 frozen scenes in the new study. Each scene contains editable coordinates produced by the Python planner. The page renders pixels offline. These exploratory results fall short of the DreamLite2 visual reference.</small>",
    )
    page = page.replace("Shape a part by hand", "Explore the generated scenes").replace(
        "Geometry lab ·", "Scene study ·"
    )
    page = (
        page.replace("__WORDPLAN__", logic)
        .replace("__CODEC__", tile)
        .replace(
            "__PAYLOAD__",
            json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c"),
        )
    )
    out = folder / "scenes.html"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(page)


if __name__ == "__main__":
    export()
