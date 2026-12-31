"""Exact same prompt and seed across caption-based and supervised interventions."""

import json

import numpy as np
from PIL import Image, ImageDraw

from motion.anchor_replay import GRAY, GREEN, INK, PAPER, text
from planning import steer, wordfield
from planning import weight_control as control
from planning.data import ROOT
from planning.model import Planner
from planning.probe import digest

OUT = ROOT / "comparison"
LABELS = [
    ("Original", "Caption planner"),
    ("Steer splits", "Stronger word votes"),
    ("Steer layout", "Word-weighted colors"),
    ("Guidance off", "Same grid as below"),
    ("Shape weights", "Supervised control"),
    ("Contour search", "12 shape draws"),
]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    model = Planner()
    board = Image.new("RGB", (1028, 1370), PAPER)
    pen = ImageDraw.Draw(board)
    text(pen, 22, 22, "One prompt, six ways to draw it", 31, True)
    text(
        pen,
        22,
        73,
        "“a giraffe”    /    Same four seeds in every row    /    No reference images at generation time",
        19,
    )
    for seed in range(4):
        text(pen, 306 + 200 * seed, 119, f"Seed {seed}", 17, True, INK, "mt")
    for i, (title, summary) in enumerate(LABELS):
        y = 151 + 199 * i
        text(pen, 20, y + 72, title, 19, True, INK)
        text(pen, 20, y + 105, summary, 15, False, GRAY)
        if i == 3:
            pen.line((18, y - 8, 1010, y - 8), fill=GRAY, width=1)
    text(
        pen,
        20,
        1354,
        "Only the last two rows use the shape signal learned from labeled outlines.",
        16,
        False,
        GREEN,
        "lb",
    )
    records = []
    prompt = "a giraffe"
    for seed in range(4):
        grid, _, _ = model.generate(prompt, seed)
        a, _ = steer.generate(model, prompt, seed)
        b, _ = wordfield.generate(model, prompt, seed)
        imgs = [model.decode(x) for x in (grid, a, b)]
        traces = []
        for strength, width in [(0, 1), (1, 1), (1, 12)]:
            prog = control.compile_grid(model, prompt, seed, strength, width)
            im = control.replay(model, prog)
            (OUT / f"{seed}_{strength}_{width}.json").write_text(
                json.dumps(prog, allow_nan=False) + "\n"
            )
            imgs.append(im)
            traces.append(prog["prior"])
        for i, img in enumerate(imgs):
            board.paste(
                img.resize(
                    (188, 188),
                    Image.Resampling.NEAREST if i < 3 else Image.Resampling.LANCZOS,
                ),
                (212 + 200 * seed, 151 + 199 * i),
            )
        records.append(
            {
                "seed": seed,
                "hashes": [digest(im) for im in imgs],
                "prior": traces,
                "changes": [
                    float(
                        np.abs(
                            np.asarray(im).astype(float) - np.asarray(imgs[3])
                        ).mean()
                    )
                    for im in imgs[4:]
                ],
            }
        )
    board.save(OUT / "giraffe.png")
    (OUT / "results.json").write_text(
        json.dumps(records, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
