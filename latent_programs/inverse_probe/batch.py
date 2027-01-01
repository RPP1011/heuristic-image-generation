"""Encode independently localized RGB crops into editable surface programs."""

import argparse
import json
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from partfirst.photos.data import BACKGROUND, SIZE, localize, photos, roster
from partfirst.photos.regions import extract
from partfirst.photos.train import batched

DEST = Path("cache/inverse_probe")
STEP = 256 / SIZE


def encode(rgb, mask):
    data = extract(rgb, mask)
    groups = {
        "world": {"pivot": [128, 128]},
        "ground": {"parent": "world", "pivot": [0, 0]},
    }
    surfaces = {
        "ground_color": {
            "parent": "ground",
            "depth": 1,
            "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
            "tilt": False,
            "tone": {"base": BACKGROUND},
        }
    }
    for index, region in enumerate([data["root"], *data["regions"]]):
        key = f"region_{index}" if index else "subject"
        pivot = ((np.asarray(region["center"]) + 0.5) * STEP).round(2).tolist()
        groups[key] = {
            "parent": "subject" if index else "world",
            "pivot": pivot,
            "turn_deg": 0,
            "scale": 1,
            "shift": [0, 0],
        }
        outline = (
            ((np.asarray(region["points"]) + 0.5) * STEP).round(1).ravel().tolist()
        )
        surface = {
            "parent": key,
            "depth": index + 2,
            "outline": outline,
            "tilt": bool(index),
            "tone": {"base": region["rgb"]},
        }
        if index:
            surface["tone"].update(across=[0, 0, 0], down=region["down"])
        surfaces[key + "_color"] = surface
    return {"units": "px at 256 square", "groups": groups, "surfaces": surfaces}


def existing(stem):
    """Only reuse complete triples generated with this version of the encoder."""
    path = stem.with_suffix(".json")
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
        scene = json.loads(data)
        if (
            "subject_color" not in scene["surfaces"]
            or "ground_color" not in scene["surfaces"]
        ):
            return None
        rgb = cv2.imread(str(stem) + ".rgb.png", cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(stem) + ".mask.png", cv2.IMREAD_UNCHANGED)
        if (
            rgb is None
            or mask is None
            or rgb.shape != (SIZE, SIZE, 3)
            or mask.shape != (SIZE, SIZE)
        ):
            return None
        if not np.any(mask) or not np.all((mask == 0) | (mask == 255)):
            return None
        return len(scene["surfaces"]) - 2, len(data), int(np.count_nonzero(mask))
    except (OSError, ValueError, KeyError, TypeError, cv2.error):
        return None


def save(example, resume=False):
    uid, word, image, weak = example
    stem = DEST / f"{uid}-{word}"
    prior = existing(stem) if resume else None
    if prior is not None:
        regions, num_bytes, area = prior
        return {
            "id": uid,
            "word": word,
            "regions": regions,
            "bytes": num_bytes,
            "area": area,
        }
    rgb, mask = localize(image, weak)
    scene = encode(rgb, mask)
    data = json.dumps(scene, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if not cv2.imwrite(str(stem) + ".rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write crop")
    if not cv2.imwrite(str(stem) + ".mask.png", mask * 255):
        raise OSError("Could not write support")
    stem.with_suffix(".json").write_bytes(data)
    return {
        "id": uid,
        "word": word,
        "regions": len(scene["surfaces"]) - 2,
        "bytes": len(data),
        "area": int(mask.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete cache entries created with this encoder version.",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True, parents=True)
    index = []
    for row in batched(partial(save, resume=args.resume), photos(False), threads=3):
        index.append(row)
        if len(index) % 240 == 0:
            print("Encoded", len(index), flush=True)
    assert len(index) == len({(r["id"], r["word"]) for r in index}) == 2418
    assert {r["id"] for r in index} == set(roster(False))
    (DEST / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(
        "Complete",
        len(index),
        "Total bytes",
        sum(row["bytes"] for row in index),
        flush=True,
    )


if __name__ == "__main__":
    main()
