"""Full images and paired color changes, retaining the failed request."""

import io
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from discovery.hidden import interval
from distinctive.data import ROOT as PRIOR

from .data import ROOT, WORDS
from .generate import strip

INK = "#153c35"
SUB = "#45675d"
BG = "#f8f6f0"


def label(draw, x, y, text, size=15, bold=False, ink=INK):
    font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
    draw.text((x, y), text, font=font, fill=ink)


def sheet(width, height, title, note):
    page = Image.new("RGB", (width, height), BG)
    pen = ImageDraw.Draw(page)
    label(pen, 24, 15, title, 22, True)
    label(pen, 24, 49, note, 14, False, SUB)
    return page, pen


def colors():
    with np.load(ROOT / "fit.npz") as f, np.load(ROOT / "lookup.npz") as bank:
        counts = np.bincount(f["terms"])
        rgb = bank["rgb"]
    sheet0, pen = sheet(
        1088,
        350,
        "What the gestures indicate",
        "Full reference set   /   Photo counts below each color. Generation omits every photo mentioning the target noun.",
    )
    for i, (w, color, n) in enumerate(zip(WORDS, rgb, counts, strict=True)):
        x, y = 24 + i % 6 * 174, 92 + i // 6 * 123
        pen.rounded_rectangle((x, y, x + 157, y + 62), 6, fill=tuple(color))
        label(pen, x, y + 69, w, 16, True)
        label(pen, x + 109, y + 70, str(n), 15, ink=SUB)
    sheet0.save(ROOT / "palette.png")


def key(i):
    return f"c{i:03d}"


def measurements(rows, images):
    assert len(rows) == 560
    out = {}
    for group, start, end, step in (
        ("original", 0, 128, 2),
        ("lessons", 128, 160, 2),
        ("pairs", 160, 560, 4),
    ):
        metrics = []
        for i in range(start, end, 2):
            a, b = rows[key(i)], rows[key(i + 1)]
            assert a["prior"] == b["prior"]
            if step == 4:
                for j in [i, i + 1]:
                    assert (
                        rows[key(j)]["sans_xy"]
                        == rows[key(j + 2 if j % 4 < 2 else j - 2)]["sans_xy"]
                    )
            else:
                assert a["outside"] == b["outside"] == 0
            d = np.abs(
                np.asarray(images[key(i)], float) - np.asarray(images[key(i + 1)])
            )
            for r in (a, b):
                metrics.append(
                    [
                        r["pixels"],
                        r["mae"],
                        np.mean([v / n for v, n in r["members"]]),
                        (d > 0).any(2).sum(),
                        d.mean(),
                    ]
                )
        fields = ["changed_pixels", "mae", "fraction_cells", "swap_pixels", "swap_mae"]
        values = np.reshape(metrics, (-1, step, len(fields))).mean(1)
        out[group] = {
            "units": len(values),
            "intervals": dict(zip(fields, interval(values), strict=True)),
            "unchanged": [
                key(i) for i in range(start, end) if not rows[key(i)]["pixels"]
            ],
        }
    return out


def display(suite, rows, images):
    def captions(i):
        prompt, _, prior = suite[key(i)]
        name, _ = strip(prompt)
        return [(prior, name), (key(i), prompt), (key(i + 1), suite[key(i + 1)][0])]

    def draw(page, pen, x, y, n, id0, caption, *, size=13):
        if id0 in rows and rows[id0]["unsupported"]:
            caption += "  *"
        label(pen, x, y, caption, size, True)
        page.paste(images[id0].resize((n, n), Image.Resampling.LANCZOS), (x, y + 23))

    page, pen = sheet(
        840,
        80 + 6 * 300,
        "Changing the color words",
        "Original at left   /   First two subjects, first two lessons and first two pairs   /   Full images at 256 px",
    )
    for j, i in enumerate([0, 2, 128, 130, 160, 164]):
        for col, (k, title) in enumerate(captions(i)):
            draw(page, pen, 24 + 268 * col, 80 + 300 * j, 256, k, title, size=12)
    page.save(ROOT / "native.png")
    for g in range(5):
        start = g * 32
        title = (
            "Original words   /   " + str(g + 1) + " of 4"
            if g < 4
            else "All 16 new words"
        )
        page, pen = sheet(
            1136,
            80 + 8 * 220,
            "Color and material    •    " + title,
            "Seed 1049   /   Original at left, then two requests. The asterisk marks an unsupported request left unchanged.",
        )
        for j in range(16):
            for c, (k, name) in enumerate(captions(start + j * 2)):
                draw(
                    page,
                    pen,
                    24 + j % 2 * 556 + c * 181,
                    80 + j // 2 * 220,
                    173,
                    k,
                    name,
                    size=12,
                )
        page.save(ROOT / ("lessons.png" if g == 4 else f"singles-{g}.png"))
    for g in range(5):
        full = g == 4
        n = 256 if full else 152
        height = 4 if full else 25
        label0 = (
            "First four pairs at native size"
            if full
            else f"Pairs {25 * g + 1} to {25 * g + 25}"
        )
        page, pen = sheet(
            4 * (n + 10) + 38,
            84 + height * (n + 72),
            label0 + "    /    Swapping colors and directions",
            "Each row keeps the same geometry and shading. The last two images reverse placement.",
        )
        for j in range(height):
            idx = 160 + 4 * (j + (0 if full else 25 * g))
            name, s, _ = suite[key(idx)]
            _, phrases = strip(name)
            nouns = [w for w, m in phrases]
            y = 81 + j * (n + 72)
            label(pen, 24, y, "   /   ".join(nouns) + f"     ·     seed {s}", 15, True)
            for col in range(4):
                k = key(idx + col)
                name, _ = strip(suite[k][0])
                words = suite[k][0].split()
                caption = words[0] + " " + name.split()[1] + " " + words[-2]
                draw(
                    page,
                    pen,
                    24 + (n + 10) * col,
                    y + 23,
                    n,
                    k,
                    caption,
                    size=14 if full else 11,
                )
        page.save(ROOT / ("reversals.png" if full else f"pairs-{g}.png"))


def run():
    suite = json.loads((ROOT / "suite.json").read_bytes())
    rows = json.loads((ROOT / "manifest.json").read_bytes())
    images = {}
    for p in (ROOT, PRIOR):
        with ZipFile(p / "images.zip") as arc:
            for k in arc.namelist():
                images[k[:-4]] = Image.open(io.BytesIO(arc.read(k))).convert("RGB")
    out = measurements(rows, images)
    print(out, flush=True)
    (ROOT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    colors()
    display(suite, rows, images)


if __name__ == "__main__":
    run()
