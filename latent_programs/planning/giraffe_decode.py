"""Separate text planning, the layout bottleneck and atom rendering on three photos."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image, ImageDraw

from codec import encode
from motion.anchor_replay import GREEN, PAPER, text
from planning.data import ROOT, pyramid, split_ids
from planning.model import Planner

PHOTOS = {
    288882: "f26b300b60b63e438dd0b7d4448165cf8fc510071810ee062739adf5e509e610",
    272364: "a412c21283703aa8822175e319638957a0fbb1e0c909d302a5c27a6188b94989",
    248810: "45f0c3ff2c7a8ff6ea3b6ae2f697e1e1254a729675d2d1c38439e36aae8c7f1b",
}
OUT = ROOT / "giraffe"


def photo(i):
    file = OUT / f"{i:012}.jpg"
    if not file.exists():
        r = requests.get(
            "https://s3.amazonaws.com/images.cocodataset.org/val2017/" + file.name,
            timeout=40,
        )
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest() == PHOTOS[i]
        file.write_bytes(r.content)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == PHOTOS[i]
    with Image.open(file) as im:
        return im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)


def compare(m, im):
    grid = encode(np.asarray(im)[None], m.prior.book)[0]
    layers = pyramid(grid[None, :, :, :3].astype("f"))
    layouts = m.prior.layouts
    coarse = np.rint(layers[8][0] * 255 / 31).astype("uint8")
    k = int(np.mean((layouts.astype(float) - coarse) ** 2, axis=(1, 2, 3)).argmin())
    program = {
        "layout": k,
        "splits": {
            str(n): split_ids(layers[2 * n], layers[n], m.trees[n]["centers"])[
                0
            ].tolist()
            for n in (8, 16)
        },
        "atoms": (grid[..., 3].astype(int) + 256 * grid[..., 4].astype(int)).tolist(),
    }
    restricted = m.decode(m.replay(program))
    try:
        m.prior.layouts = layouts.copy()
        m.prior.layouts[k] = coarse
        full = m.decode(m.replay(program))
        guess, _, _ = m.generate("a giraffe", 0, layout=k)
        sampled = m.decode(guess)
        progressive = [sampled]
        force = {}
        for n in (8, 16):
            force.update(
                {
                    (n, y, x): program["splits"][str(n)][y][x]
                    for y in range(n)
                    for x in range(n)
                }
            )
            conditioned, _, _ = m.generate("a giraffe", 0, layout=k, force=force)
            progressive.append(m.decode(conditioned))
        progressive.append(full)
    finally:
        m.prior.layouts = layouts
    return [im, m.decode(grid), full, restricted, sampled], k, progressive


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = Planner()
    board = Image.new("RGB", (1120, 905), PAPER)
    d = ImageDraw.Draw(board)
    text(d, 24, 22, "Can the decoder reconstruct a giraffe?", 31, True)
    text(
        d,
        24,
        74,
        "Every column uses information from a photograph. The last column samples the details from text and an 8 × 8 guide.",
        17,
    )
    for j, name in enumerate(
        [
            "Input photograph",
            "Direct grid",
            "Image layout",
            "Nearest layout",
            "Sampled details",
        ]
    ):
        text(d, 24 + 216 * j, 120, name, 19, True, GREEN)
    with ZipFile("data/annotations_trainval2017.zip") as f:
        meta = json.loads(f.read("annotations/instances_val2017.json"))
    study = Image.new("RGB", (1120, 905), PAPER)
    pen = ImageDraw.Draw(study)
    text(pen, 24, 22, "Which decisions restore the animal?", 31, True)
    text(
        pen,
        24,
        74,
        "Each step supplies more information from the input photo. The planner samples everything else using the same seed.",
        17,
    )
    for j, name in enumerate(
        [
            "Input photograph",
            "8 × 8 layout",
            "+ 64 splits",
            "+ 256 splits",
            "+ texture codes",
        ]
    ):
        text(pen, 24 + 216 * j, 120, name, 19, True, GREEN)
    rows = []
    for i, key in enumerate(PHOTOS):
        row = next(a for a in meta["images"] if a["id"] == key)
        assert row["license"] == 4
        source = row["flickr_url"].split("/")[-1].split("_")[0]
        images, k, progressive = compare(m, photo(key))
        errors = []
        y = 155 + 237 * i
        for j, a in enumerate(images):
            board.paste(
                a.resize((206, 206), Image.Resampling.NEAREST), (24 + 216 * j, y)
            )
            mae = float(np.abs(np.asarray(a).astype(float) - images[0]).mean())
            errors.append(mae)
            text(d, 24 + 216 * j, y + 211, f"MAE {mae:.1f}" if j else f"COCO {key}", 15)
        steps = []
        for j, a in enumerate([images[0], *progressive]):
            study.paste(
                a.resize((206, 206), Image.Resampling.NEAREST), (24 + 216 * j, y)
            )
            err = float(np.abs(np.asarray(a).astype(float) - images[0]).mean())
            steps.append(err)
            text(
                pen, 24 + 216 * j, y + 211, f"MAE {err:.1f}" if j else f"COCO {key}", 15
            )
        rows.append(
            {
                "coco_val2017": key,
                "source": "https://www.flickr.com/photo.gne?id=" + source,
                "credit": row["flickr_url"],
                "license": "CC BY 2.0",
                "layout": k,
                "mae": errors,
                "progressive": steps,
            }
        )
    text(
        d,
        24,
        871,
        "COCO val2017  •  CC BY 2.0  •  Resized and reconstructed  •  Flickr photos "
        + ", ".join(r["source"].split("=")[-1] for r in rows),
        15,
    )
    board.save(OUT / "decoder.png")
    study.paste(board.crop((0, 864, 1120, 905)), (0, 864))
    study.save(OUT / "steps.png")
    print(np.array([r["progressive"] for r in rows]).mean(0))
    (OUT / "decoder.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(np.array([r["mae"] for r in rows]).mean(0))


if __name__ == "__main__":
    main()
