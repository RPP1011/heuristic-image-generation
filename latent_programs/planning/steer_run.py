"""Unfiltered split steering with paired captions and two diagnostic readouts.

For each noun pair use the same layout and same seed for both words and all
three inference methods. The first word supplies the layout distribution on
even seeds and the second on odd seeds. Render each program and re-encode
the pixels so readouts cannot consult latent decisions or prompt metadata.

Positive margin means the readout assigned the two generated images to
their intended words over swapping them. The plural readout uses different
rows of the same learned caption tables, so it can reward distributional
shortcuts. Its spatial score removes the expected score over every shuffle
of the 64 tiles. The separately fitted scene readout uses caption weights
on automatically discovered visual contexts, with overlapping source data.
These diagnostics measure associations. They cannot establish recognition.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import softmax

from codec import encode
from planning import intent
from planning.data import pyramid, split_ids
from planning.model import Planner
from planning.steer import generate
from scenery.discover import describe, features, histogram, nearest

OUT = Path("cache/planning/steer")
PAIRS = (
    ("giraffe", "horse"),
    ("zebra", "elephant"),
    ("airplane", "train"),
    ("apple", "banana"),
)


FOLLOWUP = (("cat", "dog"), ("chair", "table"), ("car", "truck"), ("cup", "bottle"))


def plural(model, grid, words):
    """Use plural rows absent from the prompts. Re-encode final pixels before scoring."""
    levels = pyramid(grid[None, :, :, :3].astype("f"))
    w = model.w["intent"]
    score = np.zeros((2, len(words)))
    for n in (8, 16):
        ids = split_ids(levels[n * 2], levels[n], model.trees[n]["centers"]).ravel()
        y, x = np.indices((n, n)).reshape(2, -1)
        for j, word in enumerate(words):
            p = intent.plan(w, [word + "s"])
            prepared = {n: tuple(np.repeat(a, n * n, axis=0) for a in p[n])}
            votes = intent.vote(w, n, prepared, y, x)
            score[0, j] += votes[np.arange(len(ids)), ids].mean()
            # Exact mean over every permutation of the 64 non-overlapping
            # 16x16-pixel tiles. Keep local split offsets within each tile.
            size = n // 8
            reshaped = votes.reshape(8, size, 8, size, 128)
            pooled = reshaped.mean((0, 2))
            score[1, j] += pooled[y % size, x % size, ids].mean()
    return score.tolist()


def scene(grid, model, words, ctx, terms):
    """A separately trained context codebook, with no class or region lookup."""
    d = describe(grid[None], model.prior.book)
    ids = nearest(features(d, ctx, "bag"), ctx["bag_tile"]).reshape(1, 64)
    vector = np.hstack([histogram(ids), histogram(ids, spatial=True)])
    dist = np.sum((ctx["spatial_scene"] - vector) ** 2, axis=1)
    return (np.array([terms[word] for word in words]) @ softmax(-dist / 0.1)).tolist()


def gallery(output, draws, names, alternative):
    im = Image.new("RGB", (1250, 1335), "#f7f7f2")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=17, bold=False, color="#123447"):
        d.text(
            (x, y),
            s,
            font=ImageFont.truetype(
                "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
            ),
            fill=color,
            anchor="lt",
        )

    label(24, 20, "How far can we steer the split weights?", 31, True)
    label(
        24,
        70,
        "Each pair shares one layout and the same draws. All rows use only text, seeds and frozen weights.",
        19,
    )
    for j, title in enumerate(
        (
            "Original planner",
            "Spatial residual"
            if alternative == "spatial"
            else "With bounded word steering",
        )
    ):
        label(165 + 546 * j, 117, title, 19, True, "#006f62")
        for k in range(4):
            label(165 + 546 * j + 134 * k, 148, f"Seed {k}", 15)
    for i, name in enumerate(names):
        y = 178 + 141 * i
        label(24, y + 51, name, 19, True)
        for j, mode in enumerate(("base", alternative)):
            for seed in range(4):
                im.paste(draws[(name, mode, seed)], (165 + 546 * j + 134 * seed, y))
    im.save(output)


def run(pairs, out):
    out.mkdir(parents=True, exist_ok=True)
    m = Planner()
    terms = json.loads(Path("run/scene_plates.json").read_text())["terms"]
    ctx = dict(np.load("run/scene_contexts.npz"))
    rows = []
    draws = {}
    for pair in pairs:
        for seed in range(4):
            dist, _ = m.prior.distribution(pair[seed % 2])
            layout = int(np.random.default_rng(seed).choice(len(dist), p=dist))
            for mode in ("base", "steer", "spatial"):
                results = []
                for name in pair:
                    prompt = "a " + name if name in ("giraffe", "horse") else name
                    # The article "an" is a learned feature. Use the requested
                    # short prompts for the first pair. "a" is ignored by both tokenizers.
                    if mode == "base":
                        g, p, _ = m.generate(prompt, seed, layout=layout)
                    else:
                        g, p = generate(
                            m, prompt, seed, layout=layout, spatial=mode == "spatial"
                        )
                    np.testing.assert_array_equal(m.replay(p), g)
                    img = m.decode(g)
                    draws[name, mode, seed] = img
                    stem = out / f"{name}_{seed}_{mode}"
                    img.save(stem.with_suffix(".png"))
                    stem.with_suffix(".json").write_text(
                        json.dumps(p, allow_nan=False) + "\n"
                    )
                    grid = encode(np.asarray(img)[None], m.prior.book)[0]
                    full, scrambled = plural(m, grid, pair)
                    results.append(
                        {
                            "name": name,
                            "plural": full,
                            "scrambled": scrambled,
                            "scene": scene(grid, m, pair, ctx, terms),
                            "kl": float(
                                np.mean([r["kl"] for r in p["steering"]["changes"]])
                            )
                            if mode != "base"
                            else 0.0,
                        }
                    )
                margins = {}
                for metric in ("plural", "scrambled", "scene"):
                    a, b = [item[metric] for item in results]
                    margins[metric] = (a[0] - a[1]) + (b[1] - b[0])
                margins["position"] = margins["plural"] - margins["scrambled"]
                rows.append(
                    {
                        "pair": pair,
                        "mode": mode,
                        "seed": seed,
                        "layout": layout,
                        "results": results,
                        "margins": margins,
                    }
                )
            print(pair, seed, flush=True)
    summary = {}
    for mode in ("base", "steer", "spatial"):
        selected = [r for r in rows if r["mode"] == mode]
        summary[mode] = {}
        for metric in ("plural", "scrambled", "scene", "position"):
            x = np.array([r["margins"][metric] for r in selected])
            summary[mode][metric] = {
                "mean": float(x.mean()),
                "correct": int((x > 0).sum()),
                "count": len(x),
            }
    print(summary)
    (out / "scores.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, allow_nan=False) + "\n"
    )
    gallery(out / "sheet.png", draws, [w for p in pairs for w in p], "steer")
    gallery(out / "spatial.png", draws, [w for p in pairs for w in p], "spatial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--followup",
        action="store_true",
        help="evaluate four further pairs after freezing the intervention",
    )
    args = parser.parse_args()
    if args.followup:
        run(FOLLOWUP, OUT / "followup")
    else:
        run(PAIRS, OUT)
