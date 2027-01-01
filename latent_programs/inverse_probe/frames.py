"""Encode each full photo directly, without a noun, bounding box, or foreground mask."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from partfirst.photos.data import BACKGROUND, SIZE, photos, roster
from partfirst.photos.train import batched

from .batch import encode

DEST = Path("cache/inverse_frames")


def frame(image):
    # Use the same aspect-correct square canvas as the decoder. Only
    # letterbox margins are outside the evaluation domain.
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (SIZE - width) // 2, (SIZE - height) // 2
    mask = np.zeros((SIZE, SIZE), np.uint8)
    rgb = np.full((SIZE, SIZE, 3), BACKGROUND, np.uint8)
    mask[y : y + height, x : x + width] = 1
    rgb[y : y + height, x : x + width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA
    )
    scene = encode(rgb, mask)
    # The canvas extent is known exactly. A flat border is not a subject.
    left, top, right, bottom = (
        (np.array([x, y, x + width, y + height]) * 256 / SIZE).round(2).tolist()
    )
    scene["surfaces"]["subject_color"]["outline"] = [
        left,
        top,
        right,
        top,
        right,
        bottom,
        left,
        bottom,
    ]
    return scene, rgb, mask


def inputs():
    seen = set()
    for uid, _, image, _ in photos(False):
        if uid not in seen:
            seen.add(uid)
            yield uid, image
    assert seen == set(roster(False))


def save(row):
    uid, image = row
    scene, rgb, mask = frame(image)
    stem = DEST / (uid + "-frame")
    data = json.dumps(scene, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    Image.fromarray(rgb).save(stem.with_suffix(".rgb.png"), compress_level=1)
    Image.fromarray(mask * 255).save(stem.with_suffix(".mask.png"), compress_level=1)
    stem.with_suffix(".json").write_bytes(data)
    return {
        "id": uid,
        "word": "frame",
        "regions": len(scene["surfaces"]) - 2,
        "bytes": len(data),
        "area": int(mask.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=Path("scene.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.image:
        with Image.open(args.image) as photo:
            scene, _, _ = frame(
                np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
            )
        args.output.write_text(json.dumps(scene, indent=2) + "\n")
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        records = []
        for row in batched(save, inputs(), threads=2):
            records.append(row)
            if len(records) % 400 == 0:
                print("Encoded frames", len(records), flush=True)
        assert len(records) == 2000
        (DEST / "index.json").write_text(json.dumps(records, indent=2) + "\n")
