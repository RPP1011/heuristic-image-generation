"""Render development examples, checking program-level edit locality."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from regions.expanded import Expanded
from regions.model import RegionModel

TESTS = (
    ("a violin left of a guitar", "teal"),
    ("an owl right of an armchair", "amber"),
    ("a strawberry beside a lemon", "ivory"),
    ("an ambulance left of a tractor", "magenta"),
)


def main():
    baseline, model = RegionModel(), Expanded()
    plate = Image.new("RGB", (1120, 1620), "#f9f8f3")
    draw = ImageDraw.Draw(plate)

    def text(x, y, s, size=21):
        draw.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", size), fill="#193732"
        )

    text(32, 28, "Adding names and editing one object", 42)
    text(
        32,
        94,
        "Development examples   /   Seed 17   /   The last column changes only the first layer’s tint.",
        21,
    )
    for j, s in enumerate(
        ("Original vocabulary", "Expanded vocabulary", "One program edit")
    ):
        text(32 + 360 * j, 149, s, 24)
    records = []
    for i, (prompt, color) in enumerate(TESTS):
        first, old = baseline.generate(prompt, 17)
        second, p = model.generate(prompt, 17)
        if len(p["layers"]) != 2:
            raise ValueError(prompt)
        changed = deepcopy(p)
        changed["layers"][0]["color"] = color
        edited = model.render(changed)
        assert (
            edited.tobytes() == model.render(json.loads(json.dumps(changed))).tobytes()
        )
        diff = (np.asarray(second) != np.asarray(edited)).any(-1)
        chosen = changed["layers"][0]
        w, h = [round(v * 1024) for v in chosen["size"]]
        x, y = [round(v * 1024 - d / 2) for v, d in zip(chosen["center"], (w, h))]
        outside = diff.copy()
        outside[y : y + h, x : x + w] = False
        if not diff.any() or outside.any():
            raise ValueError(prompt)
        records.append(
            {
                "text": prompt,
                "base": old,
                "expanded": p,
                "edit": changed,
                "changed_pixels": int(diff.sum()),
                "outside_target_box": int(outside.sum()),
            }
        )
        top = 202 + i * 350
        text(32, top, f"{prompt}     /     {chosen['label']} → {color}")
        for j, image in enumerate((first, second, edited)):
            ox = 32 + j * 360
            plate.paste(image.resize((302, 302)), (ox, top + 35))
    print([r["changed_pixels"] for r in records])
    plate.save("cache/expanded.png")
    Path("cache/edits_expanded.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
