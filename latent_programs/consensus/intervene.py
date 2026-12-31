"""Hold the seed and pose fixed. Edit the actual weights, then construct z again."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from affinity.generate import subject
from contours.generate import draw
from discovery.geometry import decode, raster
from discovery.hidden import interval
from discovery.review import SET, tasks
from pigments.report import label, sheet

from .data import CACHE, ROOT
from .generate import plan, vocabulary
from .score import save
from .weights import flat

VARIANTS = [
    "decoded",
    "no_votes",
    "no_detail",
    "no_dispersion",
    "flat",
    "shuffle",
    "shape",
    "rgb8",
]
TITLES = [
    "Original",
    "No votes",
    "No detail",
    "No variation",
    "Flat color",
    "Shuffle RGB",
    "Outline",
    "RGB8",
]


@lru_cache
def other():
    with np.load(ROOT / "without-votes.npz") as f:
        return dict(f)


def alter(state, name, seed, alternative):
    out = state.copy()
    if name == "no_votes":
        out[..., [0, 4, 5, 6]] = alternative
    elif name == "no_detail":
        out[..., 4:7] = 0
    elif name == "no_dispersion":
        out[..., 8] = 0
    elif name == "flat":
        out = flat(state)
    elif name == "shuffle":
        mask = state[..., 7] > 0
        out[mask, 1:4] = np.random.default_rng(seed).permutation(state[mask, 1:4])
    elif name == "shape":
        out[..., 1:4] = 14
        out[..., 4:7] = 0
        out[..., 8] = 0
    elif name != "decoded":
        raise ValueError(name)
    assert np.array_equal(state[..., 7], out[..., 7])
    return out


def redraw(z, w, seed, mode):
    if mode == "rgb8":
        return {**z, "readout": "rgb8"}
    bank = vocabulary()[w]
    k, local = draw(w, seed, 0, bank)
    state, ctx, ids = bank[k]
    new = alter(state, mode, seed, other()[w][k])
    rng = np.random.default_rng(seed)
    group, _, _ = subject(
        (new, ctx, ids), local, False, rng.uniform(0.95, 1.06), rng.normal(0, 0.43, 3)
    )
    before = z["groups"][1]
    group.update(x=before["x"], y=before["y"])
    assert {k: v for k, v in before.items() if k != "parts"} == {
        k: v for k, v in group.items() if k != "parts"
    }
    if mode == "decoded":
        assert group == before
    return {**z, "groups": [z["groups"][0], group]}


def support(z):
    g = z["groups"][1]
    parts = [{**p, "gain": [0] * 3, "rgb": [31] * 3} for p in g["parts"]]
    a = (
        raster({**z, "background": [0] * 3, "groups": [{**g, "parts": parts}]})[..., 0]
        > 0
    )
    b = a.reshape(64, 4, 64, 4).any((1, 3)).repeat(4, 0).repeat(4, 1)
    return a, b


@lru_cache
def originals():
    return ZipFile(ROOT / "images.zip")


def trial(item):
    cv2.setNumThreads(1)
    key, w, s = item
    z = plan(w, s)
    a, b = support(z)
    images = []
    records = {}
    for name in VARIANTS:
        change = redraw(z, w, s, name)
        img = decode(change)
        images.append(img)
        if name == "decoded":
            old = Image.open(BytesIO(originals().read(key + ".png")))
            np.testing.assert_array_equal(img, np.array(old))
            continue
        diff = abs(img.astype(float) - images[0])
        outside = int((diff[~b] > 0).any(1).sum())
        if name != "rgb8":
            assert not outside
        records[name] = [
            float(diff[a].mean()),
            float((diff[a] > 0).any(1).mean()),
            outside,
        ]
    path = CACHE / "interventions" / (key + ".npz")
    np.savez_compressed(path, images=images)
    return key, {"word": w, "seed": s, "pixels": int(a.sum()), "values": records}


def summarize(rows):
    out = {}
    for phase, words in [
        ("original", SET["words"]),
        ("lessons", SET["lessons"]),
        ("all", [*SET["words"], *SET["lessons"]]),
    ]:
        groups = defaultdict(list)
        for row in rows.values():
            if row["word"] in words:
                groups[row["word"]].append([row["values"][k] for k in VARIANTS[1:]])
        assert set(words) == groups.keys() and all(len(v) == 4 for v in groups.values())
        data = np.stack([np.mean(v, 0) for v in groups.values()])
        out[phase] = dict(zip(VARIANTS[1:], interval(data), strict=True))
    out["fields"] = [
        "mae_on_subject",
        "fraction_changed_on_subject",
        "pixels_changed_outside_affected_blocks",
    ]
    return out


def grid(rows):
    page, pen = sheet(
        1360,
        1195,
        "What survives when one group of weights is disabled?",
        "First six single subjects in trial order. Each row keeps the same source photos, pose, placement and lighting.",
    )
    for j, title in enumerate(TITLES):
        label(pen, 24 + 165 * j, 86, title, 15, True)
    for i, (k, r) in enumerate(list(rows.items())[:6]):
        y = 116 + i * 179
        with np.load(CACHE / "interventions" / (k + ".npz")) as f:
            for j, img in enumerate(f["images"]):
                page.paste(
                    Image.fromarray(img).resize((156, 156), Image.Resampling.LANCZOS),
                    (24 + 165 * j, y),
                )
        label(pen, 24, y + 156, f"{r['word']}   /   {r['seed']}", 13, True)
    page.save(ROOT / "weights.png")


def run():
    (CACHE / "interventions").mkdir(parents=True, exist_ok=True)
    inputs = [(k, t[0], s) for k, (_, t, s) in tasks().items() if len(t) == 1]
    with ProcessPoolExecutor(3) as pool:
        rows = {}
        for key, r in pool.map(trial, inputs, chunksize=4):
            rows[key] = r
            if len(rows) % 40 == 0:
                print(len(rows), flush=True)
    save("interventions", rows)
    save("effects", summarize(rows))
    grid(rows)


if __name__ == "__main__":
    run()
