"""Offline examples. Trees depend only on the encoded image and fitted adjacency counts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from branches.affinity import PATH
from branches.coordinates import Coordinates
from branches.decoder import compare
from branches.editor import source_id
from branches.raw import ROOT
from branches.tree import at_area, group, index
from codec import render


def decode(grid, book):
    return np.rint(render(grid[None], book)[0]).astype(np.uint8)


def build():
    sample = np.load(ROOT / "display.npz")
    params = dict(np.load(PATH))
    book = np.load("run/book.npy")
    rows = []
    for key, grid in zip(sample["ids"], sample["grids"]):
        children = group(grid, book, params, "color")
        start = at_area(*index(children), 528, 64)
        rows.append(
            {
                "id": int(key),
                "source": source_id(grid, children, book),
                "grid": grid.ravel().tolist(),
                "rgb": decode(grid, book).ravel().tolist(),
                "children": children.tolist(),
                "start": start,
            }
        )
    view = Path(__file__).with_name("viewer.html").read_text()
    view = view.replace("/*DATA*/null", json.dumps(rows, separators=(",", ":")))
    (ROOT / "editor.html").write_text(
        view.replace("/*BOOK*/null", json.dumps(book.tolist()))
    )
    return rows


def board(targets):
    sample = np.load(ROOT / "display.npz")
    book = np.load("run/book.npy")
    fitted = dict(np.load(PATH))
    trials = {
        r["image"]: r
        for r in map(
            json.loads, Path("run/branch_trials.jsonl").read_text().splitlines()
        )
    }
    valid = [i for i, k in enumerate(sample["ids"]) if k in trials]
    valid.sort(key=lambda i: trials[sample["ids"][i]]["color"]["4"][1])
    picks = [valid[round((len(valid) - 1) * f)] for f in (0.9, 0.6, 0.3, 0.1)]
    result = compare(sample["rgb"][picks], book)
    panel = Image.new("RGB", (1450, 1136), "#f5f5ef")
    pen = ImageDraw.Draw(panel)

    def label(x, y, text, size=20, bold=False, ink="#1e3334"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        pen.text((x, y), text, font=font, fill=ink)

    label(32, 22, "Can we reconstruct it? Can we edit just the subject?", 38, True)
    label(
        34,
        82,
        "Same decoder in every edit. The two rightmost columns use a reference mask to pick the best regions.",
        22,
    )
    for k, title in enumerate(
        [
            "Source",
            "Decoded",
            "Two detail slots",
            "One click",
            "Up to 4 regions",
            "Grid mask",
        ]
    ):
        label(173 + k * 211, 143, title, 20, True, "#006e5e")
    for j, i in enumerate(picks):
        grid = sample["grids"][i]
        r = trials[int(sample["ids"][i])]
        children = group(grid, book, fitted, "color")
        c = Coordinates(grid, children)
        assert np.array_equal(c.decode(), grid)
        y = 181 + 218 * j
        label(28, y + 24, r["name"].replace(" ", "\n"), 19, True)
        label(28, y + 96, "#" + str(r["image"]), 16)
        label(28, y + 132, "4 regions", 15)
        label(28, y + 157, f"IoU {r['color']['4'][1]:.2f}", 19, True, "#006e5e")
        items = [sample["rgb"][i], result["baseline"][j], result["two_slot"][j]]
        for key in ["point", "4"]:
            q = c
            for node in r["color"][key][0]:
                q = q.shift(node, [10, -7, 7])
            items.append(decode(q.decode(), book))
        cells = targets[r["image"]][3]
        q = grid.copy()
        q[cells, :3] = np.clip(grid[cells, :3].astype(int) + [10, -7, 7], 0, 31)
        items.append(decode(q, book))
        for k, img in enumerate(items):
            panel.paste(
                Image.fromarray(img).resize((204, 204), Image.Resampling.NEAREST),
                (173 + k * 211, y),
            )
    label(
        32,
        1061,
        "Four examples selected across the range of overlap scores. Pink indicates a shift in the three color coordinates.",
        21,
    )
    label(
        32,
        1093,
        "The click comes from inside the reference subject. IoU measures selection overlap, regardless of the visible tint.",
        20,
    )
    panel.save(ROOT / "comparison.png")


if __name__ == "__main__":
    from branches.study import masks

    rows = build()
    targets = dict(masks({r["id"] for r in rows}))
    board(targets)
