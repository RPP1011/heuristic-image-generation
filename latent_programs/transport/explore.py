"""Local-only full-test viewer. The photos remain in the ignored cache."""

import base64
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from .data import CACHE, ROOT
from .score import annotations, at, errors, predictions


def b64(data):
    return base64.b64encode(data).decode()


def data():
    photos = np.load(CACHE / "photos.npy")
    split = json.loads((ROOT / "split.json").read_bytes())
    images = [
        b64(cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        for im in photos
    ]
    pairs = []
    with np.load(ROOT / "distances.npz") as f:
        names = f["names"]
        dist = f["distance"]
        methods = json.loads((ROOT / "landmarks.json").read_bytes())["methods"]
    i = 0
    for (name, row), ids, f, expected in zip(
        annotations(), split["pairs"], predictions(), names, strict=True
    ):
        assert name == expected
        u, v = [
            (np.array(row[k + "_kps"]) + 0.5) / row[k + "_imsize"][:2]
            for k in ("src", "trg")
        ]
        dest = at(f, u)
        e = errors(row, f)
        np.testing.assert_array_equal(dist[:, i : i + len(u)], e)
        i += len(u)
        pairs.append(
            [
                name,
                *ids,
                u.round(6).tolist(),
                v.round(6).tolist(),
                dest.round(6).tolist(),
                e.round(8).tolist(),
                (e <= 0.1).astype(int).tolist(),
            ]
        )
    assert i == dist.shape[1]
    raw = json.dumps(
        {"images": images, "pairs": pairs, "methods": methods}, separators=(",", ":")
    ).encode()
    return b64(zlib.compress(raw, 6))


def write():
    packed = data()
    html = Path(__file__).with_name("matches.html").read_text()
    out = CACHE / "matches.html"
    out.write_text(html.replace("@DATA@", packed))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    write()
