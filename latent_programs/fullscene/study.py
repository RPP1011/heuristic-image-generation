"""Unfiltered full-scene draws plus a controlled silhouette/surface crossover."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

from fullscene.model import Generator, compose
from fullscene.remix import Remix
from scenery.model import SceneModel

ROOT = Path("cache/fullscene")
PROMPTS = Path(__file__).with_name("examples.txt").read_text().splitlines()
MODES = [
    "Original",
    "Region remix",
    "Pooled",
    "Stored outline",
    "Stored surface",
    "Stored both",
]


def swap_shape(shape, paint):
    """Use normalized box coordinates. Extend the paint at missing pixels by nearest fill."""
    alpha = shape.getchannel("A")
    rgb = np.asarray(paint.convert("RGB"))
    inside = np.asarray(paint.getchannel("A")) >= 128
    if not inside.any():
        raise ValueError("empty paint support")
    y, x = distance_transform_edt(~inside, return_distances=False, return_indices=True)
    patch = Image.fromarray(rgb[y, x]).resize(shape.size, Image.Resampling.LANCZOS)
    patch.putalpha(alpha)
    return patch


def cross(g, p, model, q):
    """Hold sampled context, normalized layer boxes, tint requests and exposure policy fixed."""
    bg = g.backdrop(p)
    gen = [g.patch(layer) for layer in p["layers"]]
    mem = [model.decode_layer(r) for r in q["layers"]]
    if [(r["label"], r["color"]) for r in p["layers"]] != [
        (r["label"], r["color"]) for r in q["layers"]
    ]:
        raise ValueError("prompt parses disagree")
    # Each column uses the same normalized boxes, even when the source aspect differs.
    return [
        compose(p, bg, patches)
        for patches in (
            gen,
            [swap_shape(b, a) for a, b in zip(gen, mem, strict=True)],
            [swap_shape(a, b) for a, b in zip(gen, mem, strict=True)],
            mem,
        )
    ]


def draw(g, base, m, text, seed):
    orig, q = base.generate(text, seed)
    remix = m.compile(text, seed)
    mix, trace = m.draw(remix)
    p = g.compile(text, seed)
    images = [
        orig.resize((384, 384), Image.Resampling.LANCZOS),
        mix,
        *cross(g, p, base, q),
    ]
    hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
    return images, {
        "prompt": text,
        "seed": seed,
        "pooled": p,
        "original": q,
        "remix": remix,
        "trace": trace,
        "rgb_sha256": dict(zip(MODES, hashes, strict=True)),
    }


def sheet(rows, columns, title, subtitle, dest, side=245):
    gap = 11
    pitch = side + 53
    w = 52 + (side + gap) * len(columns) - gap
    page = Image.new("RGB", (w, 146 + pitch * len(rows)), "#f6f5f0")
    pen = ImageDraw.Draw(page)

    def label(x, y, text, sz=16, bold=False, color="#193433"):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", sz)
        pen.text((x, y), text, font=font, fill=color)
        assert pen.textlength(text, font=font) + x < w

    label(26, 17, title, 26, True)
    label(26, 58, subtitle, 15)
    for i, k in enumerate(columns):
        label(26 + i * (side + gap), 99, MODES[k], 17, True, "#116b61")
    for j, (images, record) in enumerate(rows):
        y = 139 + j * pitch
        label(26, y, record["prompt"], 17, True)
        for i, k in enumerate(columns):
            page.paste(
                images[k].resize((side, side), Image.Resampling.LANCZOS),
                (26 + i * (side + gap), y + 28),
            )
    page.save(dest)


def main():
    g = Generator()
    base = SceneModel()
    m = Remix()
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in range(3):
        rows = [draw(g, base, m, t, seed) for t in PROMPTS]
        for j, (images, r) in enumerate(rows):
            records.append(r)
            for k, im in enumerate(images):
                im.save(ROOT / f"{seed}-{j}-{k}.png")
        if seed == 0:
            sheet(
                [rows[i] for i in [0, 1, 3, 8]],
                [0, 1, 2],
                "From words to a complete scene",
                "Same text and seed. Only the pooled model runs without stored subject or background grids.",
                ROOT / "generation.png",
                284,
            )
            sheet(
                [rows[i] for i in [0, 4, 8, 11]],
                [2, 3, 4, 5],
                "What gives a subject its identity?",
                "Each row holds the generated background and boxes fixed. Stored surfaces use nearest fill outside the original mask.",
                ROOT / "swap.png",
            )
            sheet(
                rows,
                [2, 3, 4, 5],
                "Shape and surface controls",
                "Left to right we restore the original outline, surface or both to a generated scene.",
                ROOT / "all_swaps.png",
            )
        sheet(
            rows,
            [0, 1, 2],
            f"Complete scene draws  /  seed {seed}",
            "All twelve prompts. Both left columns use stored examples. The right column uses only pooled statistics.",
            ROOT / f"seed{seed}.png",
            310,
        )
    Path("run/fullscene_draws.jsonl").write_text(
        "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
            for r in records
        )
    )


if __name__ == "__main__":
    main()
