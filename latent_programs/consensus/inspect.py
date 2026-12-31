"""An offline visual diagnosis of every single-subject draw, separate from inference."""

import json
from base64 import b64decode, b64encode
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor

from contours.generate import draw
from discovery.review import SET, tasks
from pigments.report import label, sheet

from .data import CACHE, MODELS, ROOT
from .sites import surface, unpack
from .studio import MODELS as BANKS
from .studio import TITLES

COLORS = ["#ad422a", "#eca841", "#7acdb4", "#12645c", "#ebeae3", "#9b9fa0"]


def picture(a):
    pic = Image.fromarray(a)
    pic.putpalette([k for color in COLORS for k in ImageColor.getrgb(color)])
    buf = BytesIO()
    pic.save(buf, format="PNG", bits=4)
    return b64encode(buf.getvalue()).decode()


def entry(sites, bank, method, word, k, meta):
    inside = surface(bank, word, k)
    a = np.full(inside.shape, 4, dtype=np.uint8)
    known = [False] * 3
    stats = None
    layers = []
    if word in SET["words"]:
        hits, known = unpack(sites, method, word, k, inside)
        if any(known):
            n = hits.sum(0)
            a[inside] = n
            stats = [round(100 * x.mean(), 1) for x in (n >= 2, n == 3)]
        for hit, valid in zip(hits, known, strict=True):
            b = a.copy()
            b[inside] = 3 * hit if valid else 5
            layers.append(picture(b))
    if not any(known):
        a[inside] = 5
    return {
        "images": [picture(a), *layers],
        "known": known,
        "stats": stats,
        "ids": meta["sources"],
    }


def records():
    lookup = {(t[0], s): k for k, (_, t, s) in tasks().items() if len(t) == 1}
    candidates = json.loads((ROOT / "candidates.json").read_bytes())["strict"]["terms"]
    banks = [m.vocabulary() for m in BANKS]
    meta = [
        json.loads((m.ROOT / "base-sources.json").read_bytes())
        | json.loads((m.ROOT / "lessons-sources.json").read_bytes())
        for m in BANKS
    ]
    out = {}
    with ExitStack() as stack:
        sites = stack.enter_context(np.load(ROOT / "sites.npz"))
        archives = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in BANKS]
        for word in [*SET["words"], *SET["lessons"]]:
            pool = candidates[word]["pools"]["full"][:3] if word in candidates else None
            trials = out[word] = []
            for seed in SET["seeds"]:
                key = lookup[word, seed]
                indices = [draw(word, seed, 0, b[word])[0] for b in banks]
                assert len(set(indices)) == 1
                k = indices[0]
                rows = []
                for bank, method, desc, z in zip(
                    banks, MODELS, meta, archives, strict=True
                ):
                    r = entry(sites, bank, method, word, k, desc[word][k])
                    r["scene"] = b64encode(z.read(key + ".png")).decode()
                    rows.append(r)
                assert rows[0]["ids"] == rows[1]["ids"]
                trials.append(
                    {
                        "seed": seed,
                        "key": key,
                        "pose": k + 1,
                        "pool": pool,
                        "rows": rows,
                    }
                )
    return out


def comparison(data):
    first = [
        (k, t[0], s)
        for k, (kind, t, s) in tasks().items()
        if kind == "base" and len(t) == 1
    ][:4]
    page, pen = sheet(
        1044,
        1140,
        "Where do the three observations agree?",
        "First four original single subjects in trial order. Each generated image is paired with its unplaced shape.",
    )
    for i, caption in enumerate(
        ["0 on target", "1 on target", "2 on target", "3 on target", "No labels"]
    ):
        x = 24 + 204 * i
        pen.rectangle((x, 85, x + 18, 103), fill=COLORS[i if i < 4 else 5])
        label(pen, x + 26, 84, caption, 14)
    for j, title in enumerate(TITLES):
        label(pen, 140 + 300 * j, 124, title, 16, True)
    for i, (key, w, s) in enumerate(first):
        y = 158 + 234 * i
        trial = next(t for t in data[w] if t["key"] == key)
        label(pen, 24, y + 74, w, 16, True)
        label(pen, 24, y + 99, str(s), 14)
        for j, r in enumerate(trial["rows"]):
            x = 140 + j * 300
            img = Image.open(BytesIO(b64decode(r["scene"])))
            half = Image.open(BytesIO(b64decode(r["images"][0])))
            page.paste(img.resize((162, 162), Image.Resampling.LANCZOS), (x, y))
            page.paste(
                half.resize((122, 122), Image.Resampling.NEAREST), (x + 164, y + 20)
            )
            n = sum(r["known"])
            label(pen, x, y + 169, f"{n}/3 labels available", 13)
            if n == 3:
                label(pen, x + 147, y + 169, f"{r['stats'][1]:g}% all three", 13, True)
        pen.line((24, y + 207, 1020, y + 207), fill="#cdd5ca")
    label(
        pen,
        24,
        1092,
        "Missing labels give no votes. Even three votes can refer to different parts of the same kind of object.",
        14,
    )
    page.save(ROOT / "agreement.png")


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    data = records()
    comparison(data)
    page = Path(__file__).with_name("inspect.html").read_text()
    page = page.replace("TITLES_HERE", json.dumps(TITLES))
    for name, sample in [
        (CACHE / "subjects.html", data),
        (ROOT / "example.html", {w: data[w] for w in list(data)[:4]}),
    ]:
        name.write_text(
            page.replace("DATA_HERE", json.dumps(sample, separators=(",", ":")))
        )
        print(name, name.stat().st_size)


if __name__ == "__main__":
    run()
