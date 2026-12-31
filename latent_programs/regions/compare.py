"""Render a small local comparison from training examples with transfer provenance."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from regions.graft_probe import prepare
from regions.model import RegionModel


def build():
    model = RegionModel()
    table = {
        r["label"]: r for r in json.loads(Path("cache/grafts/readout.json").read_text())
    }
    labels = ["bus", "bird", "handbag", "skis"]
    canvas = Image.new("RGB", (1110, 1440), "#f7f6f1")
    draw = ImageDraw.Draw(canvas)

    def title(x, y, text, size=22, color="#20332e"):
        draw.text(
            (x, y), text, font=ImageFont.truetype("DejaVuSans.ttf", size), fill=color
        )

    title(38, 22, "Can example parts be exchanged?", 39)
    title(
        40,
        86,
        "One host outline. Same borrowed codes in both right columns. Detector cutoff 0.30.",
        21,
    )
    for j, label in enumerate(
        ["Host", "Donor", "Aligned transfer", "Shuffled transfer"]
    ):
        title(40 + j * 263, 152, label, 24)
    log = []
    for i, label in enumerate(labels):
        view, trace = prepare(model, label)
        log.append(trace)
        donor = model.render(
            {
                "resolution": 512,
                "background": 215,
                "layers": [
                    {
                        "annotation": trace["donor"],
                        "color": None,
                        "flip": False,
                        "center": [0.5, 0.5],
                        "size": [
                            0.82 * d / 48
                            for d in model.bank["c" + str(trace["donor"])].shape[1::-1]
                        ],
                    }
                ],
            }
        )
        view["donor"] = donor
        y = 202 + 298 * i
        for j, key in enumerate(["host", "donor", "aligned", "shuffled"]):
            x = 40 + j * 263
            canvas.paste(view[key].resize((240, 240)), (x, y))
            if key == "donor":
                title(x, y + 247, f"{trace['actual_fraction']:.1%} transferred", 17)
                continue
            score = table[label][key]
            title(
                x,
                y + 247,
                f"{label}   {score:.3f}",
                20,
                "#09624c" if score >= 0.3 else "#a03d2c",
            )
    title(
        40,
        1395,
        "COCO 2017 training regions   /   Development probe only   /   No text prompts",
        18,
    )
    canvas.save("cache/grafts/compare.png")
    Path("cache/grafts/traces.json").write_text(json.dumps(log))


if __name__ == "__main__":
    build()
