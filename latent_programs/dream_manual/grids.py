"""Variable grid sizes with the existing 4 by 4 block codec, separate from confluence.code.decode."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode, render
from confluence.code import book, decode

from .studio import save


def quantize(field):
    h, w, c = field.shape
    assert c == 3
    # Replicate just the last row/column to complete partial 4x4 edge cells.
    padded = np.pad(field, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge").astype("f")
    return {"width": w, "height": h, "tokens": encode(padded[None], book())[0].tolist()}


def expand(z):
    w, h = z["width"], z["height"]
    a = np.asarray(z["tokens"])
    if (
        a.shape != ((h + 3) // 4, (w + 3) // 4, 5)
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or (a > [31, 31, 31, 255, 15]).any()
    ):
        raise ValueError("Invalid color, detail or gain indices for this viewport")
    # One expansion of the entire field. No RGB tiling or interpolation.
    return render(a.astype(np.uint8)[None], book())[0, :h, :w].round().astype(np.uint8)


def check(path):
    original = json.loads((path / "tokens.json").read_bytes())
    np.testing.assert_array_equal(
        decode(original), expand({"width": 256, "height": 256, **original})
    )
    grid = path / "matched.tokens.json"
    z = json.loads(grid.read_bytes())
    pixels = expand(z)
    np.testing.assert_array_equal(
        pixels, np.asarray(Image.open(path / "matched.decoded.png"))
    )
    return pixels


def batch(root):
    summary = []
    for path in sorted(root.glob("[1-8]")) + sorted((root / "previous").glob("[1-6]")):
        row = json.loads((path / "record.json").read_bytes())
        row["folder"] = str(path.relative_to(root))
        # Input is our lossless direct render rounded to 8 bits. The paper
        # panel is used only by the separate contact sheet script.
        field = np.asarray(Image.open(path / "matched.png"))
        z = quantize(field)
        grid = path / "matched.tokens.json"
        grid.write_text(json.dumps(z, separators=(",", ":")) + "\n")
        pixels = expand(json.loads(grid.read_bytes()))
        assert list(pixels.shape[1::-1]) == row["dimensions"]
        Image.fromarray(pixels).save(path / "matched.decoded.png")
        check(path)
        error = np.abs(pixels.astype(float) - field)
        summary.append(
            {
                "folder": row["folder"],
                "width": z["width"],
                "height": z["height"],
                "rows": len(z["tokens"]),
                "columns": len(z["tokens"][0]),
                "json_bytes": grid.stat().st_size,
                "bytes_if_uint8": 5 * len(z["tokens"]) * len(z["tokens"][0]),
                "direct_to_grid_rgb_mae": round(float(error.mean()), 3),
                "rgb_sha256": sha256(pixels.tobytes()).hexdigest(),
            }
        )
        print(path.name, summary[-1]["direct_to_grid_rgb_mae"], flush=True)
    save(root / "grid-report.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.output:
        Image.fromarray(expand(json.loads(args.input.read_bytes()))).save(args.output)
    else:
        batch(args.input)
