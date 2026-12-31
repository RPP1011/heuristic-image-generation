"""Build local-only visual comparisons from the recorded two-layer trials."""

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from relations.contact import dock
from relations.data import ROOT
from relations.model import RelationModel, change


def previews(row, model, n=316):
    p = {**row["program"], "resolution": n}
    variants = {"previous": {**p, "layers": p["base"]}, "learned": p}
    variants.update(
        {side: change(p, 0, hard=side) for side in ("left", "right", "above", "below")}
    )
    variants["dock"] = dock(model, p)
    return {k: model.render(program) for k, program in variants.items()}


def uri(image):
    buf = io.BytesIO()
    image.save(buf, format="WEBP", quality=82)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def title(row):
    p = row["program"]
    a, b = p["layers"]
    bridge = p["edges"][0]["bridge"] or p["edges"][0]["hard"]
    return f"{a['label']} {bridge} {b['label']}"


def board(rows, model):
    panel = Image.new("RGB", (1232, 1074), "#f7f6f1")
    draw = ImageDraw.Draw(panel)

    def label(x, y, s, n=20, bold=False, color="#20313a"):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", n)
        draw.text((x, y), s, font=font, fill=color)

    label(36, 21, "Can a relationship transfer to a new pair?", 40, True)
    label(
        38,
        84,
        "Three selected development examples  /  Same two appearance codes across each row",
        23,
    )
    for i, s in enumerate(["Previous layout", "Learned layout", "Manual edit"]):
        label(337 + i * 294, 148, s, 23, True, "#087061")
    for i, (idx, edit) in enumerate([(55, "below"), (23, "dock"), (37, "dock")]):
        y = 196 + 280 * i
        row = rows[idx]
        p = row["program"]
        e = p["edges"][0]
        a, b = p["layers"]
        label(38, y + 18, f"TEMPLATE  {e['template']:02}", 18, True, "#087061")
        for j, s in enumerate([a["label"], e["bridge"], b["label"]]):
            label(38, y + 54 + j * 33, s, 24, j != 1)
        label(38, y + 179, "Error before / after", 18)
        loss = row["loss"]
        label(
            38,
            y + 207,
            "  →  ".join(f"{sum(loss[k]) / 3:.3f}" for k in ("original", "learned")),
            23,
            True,
        )
        pictures = previews(row, model, 266)
        for k, choice in enumerate(["previous", "learned", edit]):
            panel.paste(pictures[choice], (337 + k * 294, y))
        x = 337 + 2 * 294
        draw.rectangle((x, y, x + 102, y + 32), fill="#20313a")
        label(x + 10, y + 3, "Rest on" if edit == "dock" else edit, 18, True, "white")
    label(
        38,
        1037,
        "Error measures relative placement and size. Contact and pose can remain wrong even when error falls.",
        19,
    )
    panel.save(ROOT / "comparison.png")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = list(
        map(json.loads, Path("run/relation_layout.jsonl").read_text().splitlines())
    )
    model = RelationModel()
    board(rows, model)
    data = []
    for row in rows:
        pictures = previews(row, model, 264)
        p = row["program"]
        data.append(
            {
                "name": title(row),
                "id": row["image"],
                "edge": p["edges"][0],
                "labels": [r["label"] for r in p["layers"]],
                "scores": {k: sum(s) / 3 for k, s in row["loss"].items()},
                "views": {k: uri(pic) for k, pic in pictures.items()},
            }
        )
    template = Path(__file__).with_name("viewer.html").read_text()
    (ROOT / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(data)))
    print("Built", len(data), "comparisons")


if __name__ == "__main__":
    main()
