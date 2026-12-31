"""One passing and one failing output per task, in prompt and seed order."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def build(folder):
    scores = json.loads((folder / "audit.json").read_text())
    results = {}
    for line in (folder / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        f = Path(r["filename"])
        results[(int(f.parts[-3]), int(f.stem))] = r
    canvas = Image.new("RGB", (1470, 1190), "#f7f6f1")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, s, n=20, color="#20332e"):
        draw.text((x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", n), fill=color)

    text(32, 25, "GenEval   /   A supervised region dictionary", 42)
    text(
        33,
        93,
        "First pass and first failure in each task, ordered by prompt then seed. All 2,212 outputs count toward the score.",
        21,
    )
    names = [
        "Single object",
        "Two objects",
        "Counting",
        "Color",
        "Position",
        "Color binding",
    ]
    for j, tag in enumerate(
        ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
    ):
        x = 32 + (j % 3) * 477
        y = 162 + (j // 3) * 487
        text(x, y, names[j], 24)
        text(x + 344, y, f"{scores['tasks'][tag] * 100:.1f}%", 24)
        for col, status in enumerate((True, False)):
            entry = next(
                (
                    (k, v)
                    for k, v in sorted(results.items())
                    if v["tag"] == tag and v["correct"] == status
                ),
                None,
            )
            if entry is None:
                continue
            (i, k), v = entry
            l = x + col * 224
            im = Image.open(f"cache/thumbs/{i}-{k}.jpg")
            canvas.paste(im.resize((211, 211)), (l, y + 50))
            text(
                l,
                y + 275,
                ("PASS" if status else "FAIL") + f"   {i:05d} · {42 + k}",
                16,
                "#0b6846" if status else "#a03d2c",
            )
            import textwrap

            text(l, y + 310, textwrap.fill(v["prompt"], 20), 17)
            if not status:
                text(
                    l,
                    y + 404,
                    textwrap.fill(v["reason"].splitlines()[0], 25)[:78],
                    14,
                    "#87371c",
                )
    text(
        33,
        1140,
        f"Macro mean   {scores['macro']:.4f}      /      DreamLite2   0.7500      /      COCO training masks and quantized photo regions",
        21,
    )
    canvas.save("cache/region-summary.png")


if __name__ == "__main__":
    build(Path("benchmarks/geneval/regions01"))
