"""Print a fixed contact sheet, a complete blind review and manual edits."""

import base64
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .generate import decode, plan, written
from .motion import CACHE, OUT

GREEN = "#124539"
INK = "#1a2f33"
PAPER = "#f6f5ed"


def text(d, p, t, size=16, fill=INK):
    d.text(p, t, font=ImageFont.load_default(size=size), fill=fill)


def board():
    examples = [
        "sky",
        "grass",
        "water",
        "snow",
        "person",
        "bird",
        "car",
        "train",
        "tree",
        "building",
        "road",
        "mountain",
        "table",
        "chair",
        "bottle",
        "food",
    ]
    img = Image.new("RGB", (1200, 960), PAPER)
    d = ImageDraw.Draw(img)
    text(d, (28, 22), "From a word to an image", 32, GREEN)
    text(
        d,
        (28, 68),
        "The same 16 terms as the earlier decoder    /    Seed 23    /    Aligned training views",
        18,
    )
    for i, w in enumerate(examples):
        x, y = 28 + 144 * (i % 8), 114 + 174 * (i // 8)
        text(d, (x, y + 138), w, 16)
        img.paste(
            Image.fromarray(decode(plan(w, 23, aligned=True))).resize((134, 134)),
            (x, y),
        )
    text(d, (28, 484), "Change one phrase", 26, GREEN)
    text(
        d,
        (28, 522),
        "Both subjects come from learned distributions. The placement rule is written by hand.",
        17,
    )
    for j, p in enumerate(
        (
            "elephant left of train",
            "elephant right of train",
            "bird left of train",
            "boat above water",
        )
    ):
        x = 28 + 288 * j
        img.paste(
            Image.fromarray(decode(plan(p, 23, aligned=True))).resize((270, 270)),
            (x, 562),
        )
        text(d, (x, 846), p, 18)
    text(
        d,
        (28, 912),
        "Research output    /    Colors and broad layouts can survive while the subject remains ambiguous.",
        17,
        GREEN,
    )
    img.save(OUT / "prompts.png")


def manual():
    z = written()
    (OUT / "by-hand.json").write_text(json.dumps(z, indent=2) + "\n")
    one = deepcopy(z)
    one["groups"][0]["nodes"][0][3:6] = [10, 27, 16]
    both = deepcopy(z)
    both["shared"] = {"12": [-16, 15, 12]}
    move = deepcopy(z)
    move["groups"][0]["center"][1] -= 6
    views = [decode(p) for p in (z, one, both, move)]
    img = Image.new("RGB", (900, 281), PAPER)
    d = ImageDraw.Draw(img)
    counts = {}
    for i, (image, title) in enumerate(
        zip(views, ["By hand", "Edit one occurrence", "Edit type 12", "Move group 1"])
    ):
        x = 20 + 220 * i
        img.paste(Image.fromarray(image), (x, 20))
        text(d, (x, 226), title, 17, GREEN)
        changed = np.any(image != views[0], 2)
        counts[title] = [int(changed[:, :96].sum()), int(changed[:, 96:].sum())]
    assert counts["Edit one occurrence"][0] and not counts["Edit one occurrence"][1]
    assert all(counts["Edit type 12"]) and not counts["Move group 1"][1]
    img.save(OUT / "edits.png")
    (OUT / "edits.json").write_text(json.dumps(counts, indent=2) + "\n")


def panel(data, words):
    img = Image.new("RGB", (1096, 1036), PAPER)
    d = ImageDraw.Draw(img)
    text(d, (28, 22), "What did the prompt add?", 29, GREEN)
    text(
        d,
        (28, 65),
        "Every eighth eligible term, alphabetical order    /    Seed 23",
        17,
    )
    for i, (key, title) in enumerate(
        zip(
            [
                "prior_decode",
                "original",
                "aligned",
                "mean_only",
                "scrambled",
                "reencoded",
            ],
            [
                "Earlier filter",
                "Pooled",
                "Aligned",
                "No motif detail",
                "Scrambled",
                "Photo input*",
            ],
        )
    ):
        x = 161 + i * 154
        text(d, (x, 110), title, 16, GREEN)
        for j in range(8):
            y = 145 + 105 * j
            if i == 0:
                text(d, (30, y + 32), words[8 * j], 18)
            img.paste(Image.fromarray(data[key][8 * j]).resize((98, 98)), (x, y))
    text(
        d,
        (30, 994),
        "* Re-encoded from a held-out photograph to check the decoder. Only the first five columns use text alone.",
        16,
    )
    img.save(OUT / "comparison.png")


def review(data, words):
    rng = np.random.default_rng(805)
    jobs = []
    # A balanced random order, separate response and reveal phases.
    for j in rng.permutation(len(words)):
        choices = list(
            rng.choice([w for w in words if w != words[j]], 3, replace=False)
        ) + [words[j]]
        rng.shuffle(choices)
        f = io.BytesIO()
        Image.fromarray(data["aligned"][j]).save(f, format="PNG")
        jobs.append([base64.b64encode(f.getvalue()).decode(), choices, words[j]])
    page = (
        Path("assemblies/blind.html").read_text().replace("__JOBS__", json.dumps(jobs))
    )
    (CACHE / "blind-review.html").write_text(page)


if __name__ == "__main__":
    board()
    manual()
    with np.load(CACHE / "drawings.npz") as f:
        data = {k: f[k] for k in f}
    words = json.loads((OUT / "prompts.json").read_text())["words"]
    panel(data, words)
    review(data, words)
