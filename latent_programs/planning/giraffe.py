"""Show the first four unfiltered outputs and a controlled noun swap."""

import json

import numpy as np
from PIL import Image, ImageDraw

from motion.anchor_replay import GREEN, PAPER, text
from planning.data import ROOT
from planning.model import Planner
from planning.probe import digest
from planning.trace import trace

PROMPTS = ("a giraffe", "a horse", "a giraffe standing in a grassy field")


def main():
    model = Planner()
    out = ROOT / "giraffe"
    out.mkdir(parents=True, exist_ok=True)
    board = Image.new("RGB", (896, 858), PAPER)
    pen = ImageDraw.Draw(board)
    text(pen, 24, 22, "Can the planner draw a giraffe?", 30, True)
    text(
        pen,
        24,
        70,
        "First four seeds, left to right. The planner generated each 128 × 128 image from text.",
        18,
    )
    records = []
    for seed in range(4):
        for i, prompt in enumerate(PROMPTS):
            grid, p, r = model.generate(prompt, seed, inspect=True)
            np.testing.assert_array_equal(model.replay(p), grid)
            image = model.decode(grid)
            filename = f"{i}_{seed}.png"
            image.save(out / filename)
            if not seed:
                text(pen, 24, 112 + 242 * i, f"“{prompt}”", 20, True, GREEN)
            board.paste(
                image.resize((204, 204), Image.Resampling.NEAREST),
                (24 + 214 * seed, 144 + 242 * i),
            )
            decision = trace(model, grid, p, r, 64, 64)
            for suffix, obj in (("program", p), ("trace", decision)):
                (out / f"{i}_{seed}_{suffix}.json").write_text(
                    json.dumps(obj, indent=2, allow_nan=False) + "\n"
                )
            row = {
                "prompt": prompt,
                "seed": seed,
                "layout": decision["layout"],
                "image": filename,
                "pixels_sha256": digest(image),
            }
            if i == 0:
                _, control, _ = model.generate("a horse", seed, layout=p["layout"])
                row["split_changes_at_fixed_layout"] = sum(
                    int((np.array(v) != control["splits"][n]).sum())
                    for n, v in p["splits"].items()
                )
            records.append(row)
            print(prompt, seed, p["layout"], row.get("split_changes_at_fixed_layout"))
    board.save(out / "sheet.png")
    (out / "index.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
