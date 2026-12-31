"""Frozen multi-clause comparisons. Keep every program outcome, including misses."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image

from affinity.edits import png
from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import SET
from layout.place import axis_sign
from pigments.report import label, sheet

from .grammar import offsets
from .historical import compile_scene

ROOT = Path("run/tableau")
EXAMPLES = [
    "A small yellow bird above a large blue boat. A red car left of the boat.",
    "A red airplane above a blue airplane. A small white clock right of the red airplane.",
    "A small green apple left of a large brown bear. A yellow banana below the apple. A red umbrella above the bear.",
    "A large green tree right of a blue bicycle. A small red hat above the bicycle.",
]
COLUMNS = [
    "plain_order",
    "detailed_order",
    "plain_size",
    "detailed_size",
    "painted_first",
    "painted_all",
    "color_edit_visible",
    "outside_pixels",
    "plain_clipped",
    "detailed_clipped",
    "plain_intersection",
    "detailed_intersection",
    "edit_pixels",
]


def cases():
    words = sorted([*SET["words"], *SET["lessons"]])
    for i, a in enumerate(words):
        b, c = [words[(i + n) % 80] for n in (17, 39)]
        h = ["left of", "right of"][i % 2]
        v = ["above", "below"][i // 2 % 2]
        plain = f"A {a} {h} a {b}. A {c} {v} the {b}."
        detailed = (
            f"A small red {a} {h} a large blue {b}. A medium yellow {c} {v} the {b}."
        )
        for seed in SET["seeds"]:
            yield (
                a,
                b,
                c,
                seed,
                [plain, detailed, detailed.replace("small red", "small green")],
            )


def bounds(g):
    return offsets(g) * g["width"] / 100 + [g["x"], g["y"]]


def shape(z, meta):
    b = np.stack([bounds(g) for g in z["groups"][1:]])
    wh = (b[:, 1] - b[:, 0]).max(1)
    ok = True
    for i, r, j in meta["relations"]:
        k, sign = axis_sign(r)
        left, right = (i - 1, j - 1) if sign < 0 else (j - 1, i - 1)
        ok &= bool(b[left, 1, k] < b[right, 0, k])
    low = np.maximum(b[:, None, 0], b[None, :, 0])
    high = np.minimum(b[:, None, 1], b[None, :, 1])
    overlap = np.triu((high > low).all(-1), 1).any()
    return [
        int(ok),
        int(wh[0] < wh[2] < wh[1]),
        int(b.min() < 0 or b.max() > 256),
        int(overlap),
    ]


def same(p, q):
    return all(p[k] == q[k] for k in p if k != "rgb")


def process(item):
    cv2.setNumThreads(1)
    a, b, c, seed, prompts = item
    states = []
    for p in prompts:
        z, info = compile_scene(p, seed)
        assert [e["noun"] for e in info["entities"]] == [a, b, c]
        assert [a[::2] for a in info["relations"]] == [[1, 2], [3, 2]]
        states.append((z, info))
    (base, meta), (colored, details), (edit, after) = states
    assert base["groups"][0] == colored["groups"][0] == edit["groups"][0]
    assert colored["groups"][2:] == edit["groups"][2:]
    changed = []
    for i, (u, v, w) in enumerate(
        zip(base["groups"][1:], colored["groups"][1:], edit["groups"][1:], strict=True),
        1,
    ):
        assert u["regions"] == v["regions"] == w["regions"]
        assert (
            meta["entities"][i - 1]["pose"]
            == details["entities"][i - 1]["pose"]
            == after["entities"][i - 1]["pose"]
        )
        assert all(v[k] == w[k] for k in v if k != "parts")
        assert all(
            same(x, y) and same(y, z)
            for x, y, z in zip(u["parts"], v["parts"], w["parts"], strict=True)
        )
        changed.append(
            sum(
                x["rgb"] != y["rgb"]
                for x, y in zip(u["parts"], v["parts"], strict=True)
            )
        )
    pics = [decode(z) for z, _ in states]
    diff = (pics[1] != pics[2]).any(2)
    # Project every cell of the edited occurrence to decoder blocks, including the soft rim.
    g = colored["groups"][1]
    p = np.array([[x["x"], x["y"]] for x in g["parts"]], float)
    t = np.deg2rad(g["angle"])
    co, si = np.cos(t), np.sin(t)
    xy = p @ np.array([[co, si], [-si, co]]) * g["width"] / 100 + [g["x"], g["y"]]
    radius = 2 * (abs(co) + abs(si)) * g["width"] / 100
    start = np.floor((xy - radius) / 4).astype(int).clip(0, 64)
    stop = np.ceil((xy + radius) / 4).astype(int).clip(0, 64)
    valid = np.zeros((64, 64), bool)
    for (x, y), (u, v) in zip(start, stop, strict=True):
        valid[y:v, x:u] = True
    outside = (diff & ~valid.repeat(4, 0).repeat(4, 1)).sum()
    v, w = shape(base, meta), shape(colored, details)
    record = [
        v[0],
        w[0],
        v[1],
        w[1],
        int(changed[0] > 0),
        int(all(changed)),
        int(diff.any()),
        int(outside),
        v[2],
        w[2],
        v[3],
        w[3],
        int(diff.sum()),
    ]
    return {
        "seed": seed,
        "prompts": prompts,
        "details": details,
        "repainted": changed,
        "values": record,
    }, [png(a) for a in pics]


def summarize(rows):
    data = np.stack([r["values"] for r in rows])
    d = data.reshape(80, 4, -1).mean(1)
    return {
        "columns": COLUMNS,
        "sums": data.sum(0).tolist(),
        "means": interval(d),
        "size_change": interval(d[:, 3] - d[:, 2]),
    }


def run():
    ROOT.mkdir(exist_ok=True)
    rows = []
    with (
        ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool,
        ZipFile(ROOT / "triples.zip", "w") as arc,
    ):
        for i, (r, pics) in enumerate(pool.map(process, cases(), chunksize=2)):
            rows.append(r)
            for field, pic in zip(["plain", "detailed", "green"], pics, strict=True):
                arc.writestr(ZipInfo(f"{i:03d}-{field}.png"), pic)
            if len(rows) % 40 == 0:
                print(len(rows), flush=True)
    for name, record in [("trials", rows), ("stats", summarize(rows))]:
        (ROOT / (name + ".json")).write_text(json.dumps(record, indent=1) + "\n")
    print(summarize(rows)["sums"], flush=True)


def demos():
    page, pen = sheet(
        1050,
        1308,
        "How much detail reaches the picture?",
        "Same pose draws and seed 1049 throughout. The last column changes one color word.",
    )
    for x, name in zip(
        [24, 366, 708],
        ["Base description", "With colors and sizes", "One color changed"],
        strict=True,
    ):
        label(pen, x, 83, name, 17, True)
    import re

    out = []
    for i, prompt in enumerate(EXAMPLES):
        first = next(
            c for c in prompt.lower().split() if c in ("yellow", "red", "green")
        )
        new = "purple" if first == "green" else "green"
        plain = re.sub(
            r"\b(?:red|white|blue|brown|green|yellow|large|small|medium) ", "", prompt
        )
        # A bare definite mention would be ambiguous for repeated nouns. Keep
        # only those identifying colors for the two-plane comparison.
        if i == 1:
            plain = prompt.replace("small white ", "")
        other = prompt.replace(first + " ", new + " ")
        y = 123 + 293 * i
        label(pen, 24, y, prompt, 14, True)
        for j, p in enumerate([plain, prompt, other]):
            z, info = compile_scene(p, 1049)
            out.append([p, info])
            page.paste(Image.fromarray(decode(z)), (24 + 342 * j, y + 25))
    page.save(ROOT / "examples.png")
    (ROOT / "examples.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    demos()
    run()
