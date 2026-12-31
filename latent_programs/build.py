"""Export a standalone offline viewer with generated programs and dictionary only."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_evolution import build as build_evolution
from build_prediction import build as build_prediction
from build_rules import build as build_rules
from objects import build as build_objects
from program import ROOT, Model


def build(samples=False):
    m = Model()
    examples = []
    page_image = Image.new("RGB", (848, 520), "#f3f2ec")
    draw = ImageDraw.Draw(page_image)
    font = ImageFont.load_default(size=17)
    for i, word in enumerate(
        ["sky", "green grass", "snow", "water", "sunset", "street", "kitchen", "train"]
    ):
        code, meta = m.generate(word, seed=11 + i)
        x, y = 16 + 206 * (i % 4), 16 + 252 * (i // 4)
        page_image.paste(
            Image.fromarray(m.decode(code)).resize(
                (198, 198), Image.Resampling.NEAREST
            ),
            (x, y),
        )
        draw.text((x, y + 205), word, fill="#194f3c", font=font)
        examples.append({"word": word, "meta": meta, "code": code.tolist()})
    if samples:
        page_image.save(ROOT / "samples.png")
    data = {
        "samples": examples,
        "book": m.book.tolist(),
        "alpha": float(m.alpha),
        "temp": float(m.temp),
        "prior": m.prior.round(9).tolist(),
        "audit": json.loads((ROOT / "run/audit.json").read_text()),
    }
    with np.load(ROOT / "run/groups.npz") as saved:
        for key in ("group", "tables", "weights"):
            data[key] = saved[key].tolist()
        data["marginals"] = []
        for table in saved["tables"]:
            joint = table.reshape((16,) * 4) / table.sum()
            data["marginals"].append(
                [
                    joint.sum(tuple(i for i in range(4) if i != slot)).tolist()
                    for slot in range(4)
                ]
            )
    data["rules"] = json.loads((ROOT / "run/rules.json").read_text())
    data["stamp"] = json.loads((ROOT / "run/groups.json").read_text())["transfers"][
        "patterns"
    ]
    page = (
        (ROOT / "viewer.html")
        .read_text()
        .replace("/*GROUP_CODE*/", (ROOT / "group_view.js").read_text())
        .replace("/*MODEL*/null", json.dumps(data, separators=(",", ":")))
    )
    (ROOT / "inspector.html").write_text(page)
    build_rules()
    build_evolution()
    build_prediction()
    build_objects()


if __name__ == "__main__":
    import sys

    build("--samples" in sys.argv)
