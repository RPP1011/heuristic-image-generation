"""Export a static contact sheet and a separate small decoder comparison."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from confluence.code import decode
from tabby.program import compile_scene

from .generate import HERE, make, sample


def font(name, size):
    return ImageFont.truetype("DejaVuSans" + name + ".ttf", size)


def package(root):
    rows = sample()
    assert rows == json.loads((root / "selected.json").read_bytes())
    subprocess.run(["node", str(HERE / "baseline.mjs"), str(root)], check=True)
    for result in json.loads((root / "baseline/results.json").read_bytes()):
        if "error" in result:
            continue
        base = root / "baseline" / f"{result['number']}.rgba"
        Image.frombytes("RGBA", (1024, 1024), base.read_bytes()).convert("RGB").save(
            base.with_suffix(".png")
        )
        base.unlink()
    rgba = subprocess.check_output(["node", str(HERE / "wide.mjs"), str(root / "4")])
    Image.frombytes("RGBA", (2048, 1024), rgba).convert("RGB").save(
        root / "4/panorama.png"
    )
    w = 452
    sheet = Image.new("RGB", (3 * w + 96, 2 * w + 302), "#F6F2E9")
    d = ImageDraw.Draw(sheet)
    d.text((23, 16), "DreamLite2 prompt sample", font=font("-Bold", 30), fill="#242526")
    d.text(
        (sheet.width - 24, 30),
        "SIX ILLUSTRATIONS    /    STRUCTURAL SCENES",
        anchor="ra",
        font=font("-Bold", 16),
        fill="#875735",
    )
    compact = Image.new("RGB", (256 * 3 + 16, 256 * 2 + 12), "#F6F2E9")
    body = font("", 18)
    for i, row in enumerate(rows):
        folder = root / str(i + 1)
        plan = json.loads((folder / "plan.json").read_bytes())
        assert plan["prompt"] == row["prompt"]
        spec, scene = make(row["prompt"], plan["seed"])
        assert scene == json.loads((folder / "scene.json").read_bytes())
        assert spec == plan["attributes"]
        tokens = json.loads((folder / "tokens.json").read_bytes())
        assert compile_scene(scene) == tokens
        np.testing.assert_array_equal(
            decode(tokens), np.asarray(Image.open(folder / "decoded.png"))
        )
        compact.paste(
            Image.open(folder / "decoded.png"), (4 + (i % 3) * 260, 4 + i // 3 * 260)
        )
        x = 24 + (i % 3) * (w + 24)
        y = 70 + i // 3 * (w + 110)
        im = Image.open(folder / "field-1024.png")
        assert im.size == (1024, 1024)
        sheet.paste(im.resize((w, w), Image.Resampling.LANCZOS), (x, y))
        d.text((x, y + w + 10), f"{i + 1:02}", font=font("-Bold", 18), fill="#a14925")
        lines = [""]
        for word in row["prompt"].split():
            if d.textlength(lines[-1] + " " + word, font=body) > w - 37:
                lines.append(word)
            else:
                lines[-1] = (lines[-1] + " " + word).lstrip()
        assert len(lines) <= 3
        d.multiline_text(
            (x + 36, y + w + 10), "\n".join(lines), fill="#242526", font=body, spacing=4
        )
    compact.save(root / "decoder.png")
    sheet.save(root / "sample.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    package(cli.parse_args().out)
