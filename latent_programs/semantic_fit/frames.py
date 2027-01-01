"""Verify small full-frame study inputs or recreate them from local COCO JPEGs."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .recognize import frame, splits
from .sources import HERE


def reduce_jpeg(buf):
    rgb = cv2.imdecode(
        np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 160 / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (160 - w) // 2, (160 - h) // 2
    field = np.full((160, 160, 3), [241, 237, 222], np.uint8)
    field[y : y + h, x : x + w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((160, 160), np.uint8)
    mask[y : y + h, x : x + w] = 255
    return field, mask


def verify(folder):
    ledger = json.loads((HERE / "frame_hashes.json").read_text())
    uids = {str(k) for pool in splits().values() for row in pool.values() for k in row}
    assert set(ledger) == uids
    for uid, rec in ledger.items():
        stem = Path("cache/inverse_frames") / f"{uid}-frame"
        image = stem.with_suffix(".rgb.png")
        mask = stem.with_suffix(".mask.png")
        if not (image.exists() and mask.exists()) and folder is not None:
            path = folder / f"{int(uid):012d}.jpg"
            if not path.exists():
                path = folder / f"{uid}.jpg"
            buf = path.read_bytes()
            if hashlib.sha256(buf).hexdigest() != rec["jpeg"]:
                raise ValueError(f"JPEG hash differs for {uid}")
            a, m = reduce_jpeg(buf)
            if hashlib.sha256(a).hexdigest() != rec["rgb"]:
                raise ValueError(f"Resize mismatch for {uid}. Check OpenCV version.")
            stem.parent.mkdir(exist_ok=True, parents=True)
            for data, p in [(a, image), (m, mask)]:
                if not p.exists():
                    Image.fromarray(data).save(p)
        rgb, _ = frame(uid)
        if hashlib.sha256(rgb).hexdigest() != rec["rgb"]:
            raise ValueError(f"RGB hash differs for {uid}")
    print("Verified", len(uids), "complete 160-square frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path)
    verify(cli.parse_args().folder)
