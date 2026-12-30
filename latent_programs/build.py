"""Export a standalone offline viewer with generated programs and dictionary only."""

import json

from PIL import Image, ImageDraw, ImageFont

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
    page = (
        (ROOT / "viewer.html")
        .read_text()
        .replace("/*MODEL*/null", json.dumps(data, separators=(",", ":")))
    )
    (ROOT / "inspector.html").write_text(page)


if __name__ == "__main__":
    import sys

    build("--samples" in sys.argv)
