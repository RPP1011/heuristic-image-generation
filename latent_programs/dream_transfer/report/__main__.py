"""Check replay, measure the transfer and visualise every result."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from confluence.code import decode
from dream_sample.generate import save
from dream_transfer.trial import snapshot
from tabby.program import compile_scene

PAPER = "#f8f6ef"
INK = "#172f34"
FADED = "#485f63"
ACCENT = "#a0472d"
MOSS = "#166859"
KEYS = ["browser", "previous", "frozen", "transfer"]


def font(size, heavy=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if heavy else "") + ".ttf", size)


def wrap(d, text, f, width):
    lines = [""]
    for word in text.split():
        current = (lines[-1] + " " + word).strip()
        if d.textlength(current, font=f) > width:
            lines.append(word)
        else:
            lines[-1] = current
    return "\n".join(lines)


def folder(out, row, key):
    r = row["results"][key]
    return (
        out / "test" / str(row["number"]) / r["scene_folder"]
        if "scene_folder" in r
        else None
    )


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def measure(out, rows):
    assert snapshot(out / "fit") == json.loads((out / "test/frozen.json").read_bytes())
    checked = set()
    stats = {}
    for key in KEYS:
        geometry, images = set(), set()
        rendered = []
        for row in rows:
            path = folder(out, row, key)
            if not path:
                continue
            rendered.append(row["number"])
            scene = json.loads((path / "scene.json").read_bytes())
            assert digest(scene) == row["results"][key]["scene_sha256"]
            if path not in checked:
                tokens = json.loads((path / "tokens.json").read_bytes())
                assert compile_scene(scene) == tokens
                np.testing.assert_array_equal(
                    decode(tokens), np.asarray(Image.open(path / "decoded.png"))
                )
                checked.add(path)
            images.add(sha256(Image.open(path / "decoded.png").tobytes()).hexdigest())
            for s in scene["surfaces"].values():
                s.pop("tone", None)
                s.pop("grain", None)
            geometry.add(digest(scene))
        stats[key] = {
            "rendered": rendered,
            "distinct_geometry": len(geometry),
            "distinct_decodes": len(images),
        }
    comparison = {}
    for row in rows:
        pred = folder(out, row, "transfer")
        if not pred:
            continue
        x = np.asarray(Image.open(pred / "decoded.png"))
        changes = {}
        for key in KEYS[:-1]:
            path = folder(out, row, key)
            if path:
                y = np.asarray(Image.open(path / "decoded.png"))
                changes[key] = int(np.any(x != y, axis=2).sum())
        comparison[row["number"]] = changes
    result = {
        "summary": stats,
        "changed_pixels_at_256": comparison,
        "checked_folders": len(checked),
    }
    save(out / "measurements.json", result)
    print(result, flush=True)


def sheet(out, rows):
    yes = [r for r in rows if folder(out, r, "transfer")]
    no = [r for r in rows if not folder(out, r, "transfer")]
    width = 1500
    margin = 32
    gap = 20
    tile = (width - 2 * margin - 3 * gap) // 4
    img = Image.new("RGB", (width, 1200), PAPER)
    d = ImageDraw.Draw(img)
    d.text(
        (margin, 24),
        "DreamLite2  /  Eight remaining prompts",
        fill=INK,
        font=font(35, True),
    )
    d.text(
        (width - margin, 36),
        "6 TRAINING SCENES     /     FIXED SEED 2024",
        font=font(17, True),
        anchor="ra",
        fill=MOSS,
    )
    d.text((margin, 81), "Four renders", font=font(24, True), fill=MOSS)
    d.text(
        (width - margin, 86),
        "Each image is a direct 1024 × 1024 scene render, reduced here.",
        font=font(18),
        fill=FADED,
        anchor="ra",
    )
    bottom = 0
    for j, row in enumerate(yes):
        x = margin + j * (tile + gap)
        path = folder(out, row, "transfer")
        im = Image.open(path / "field-1024.png")
        assert im.size == (1024, 1024)
        img.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x, 127))
        y = 127 + tile + 14
        d.text((x, y), f"{row['number']:02}", font=font(19, True), fill=ACCENT)
        f = font(18)
        value = wrap(d, row["prompt"], f, tile - 38)
        d.multiline_text((x + 37, y), value, font=f, spacing=4, fill=INK)
        bottom = max(
            bottom, d.multiline_textbbox((x + 37, y), value, font=f, spacing=4)[3]
        )
    y = bottom + 28
    d.line((margin, y, width - margin, y), fill="#cec9bb", width=2)
    y += 20
    d.text(
        (margin, y), "Four prompts produced no scene", font=font(24, True), fill=ACCENT
    )
    y += 50
    for row in no:
        d.text((margin, y), f"{row['number']:02}", font=font(19, True), fill=ACCENT)
        d.text((margin + 44, y), row["prompt"], font=font(19), fill=INK)
        y += 34
    img.crop((0, 0, width, y + 20)).save(out / "sample.jpg", quality=95, subsampling=0)


def compare(out, rows):
    img = Image.new("RGB", (1450, 1400), PAPER)
    d = ImageDraw.Draw(img)
    d.text(
        (28, 20),
        "Which details did the planner carry over?",
        font=font(30, True),
        fill=INK,
    )
    d.text(
        (28, 69),
        "Original 256 × 256 decodes for every prompt accepted by at least one planner. All four rejected prompts 03, 05, 06 and 07.",
        font=font(18),
        fill=FADED,
    )
    for i, title in enumerate(
        ["Browser", "Six-scene parser", "Fitted controls", "Controls + color"]
    ):
        d.text(
            (354 + 272 * i + 128, 117),
            title,
            font=font(21, True),
            fill=MOSS if i == 3 else INK,
            anchor="ma",
        )
    n = 0
    for row in rows:
        if not any(folder(out, row, k) for k in KEYS):
            continue
        y = 158 + n * 273
        n += 1
        d.text(
            (28, y),
            f"{row['number']:02}   /   FIG. {row['figure'].split(' · ')[0]}",
            font=font(18, True),
            fill=ACCENT,
        )
        f = font(19)
        d.multiline_text(
            (28, y + 40), wrap(d, row["prompt"], f, 298), font=f, fill=INK, spacing=6
        )
        for j, k in enumerate(KEYS):
            x = 354 + 272 * j
            path = folder(out, row, k)
            if path:
                img.paste(Image.open(path / "decoded.png"), (x, y))
            else:
                d.rectangle((x, y, x + 255, y + 255), fill="#eae7de")
                d.text(
                    (x + 128, y + 128),
                    "No scene",
                    fill=FADED,
                    font=font(18),
                    anchor="mm",
                )
    img.crop((0, 0, 1450, y + 282)).save(out / "control.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    root = cli.parse_args().out
    data = json.loads((root / "test/results.json").read_bytes())
    sheet(root, data)
    compare(root, data)
    measure(root, data)
