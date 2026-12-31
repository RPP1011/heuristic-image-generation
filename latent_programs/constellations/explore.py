"""Build a local inspector for every link, every method and arbitrary source points."""

import base64
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from transport.score import errors

from .data import CACHE, ROOT
from .match import METHODS, hide
from .score import annotations, predictions


def b64(data):
    return base64.b64encode(data).decode()


def pack():
    photos = np.load(CACHE / "photos.npy")
    split = json.loads((ROOT / "split.json").read_bytes())
    pictures = [
        b64(cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])[1])
        for im in photos
    ]
    with np.load(ROOT / "distances.npz") as f:
        names = f["names"]
        flags = f["flipped"]
        dist = f["distance"]
        fresh = f["fresh"]
    i = 0
    payload = []
    chunks = []
    fields = []

    def flush():
        # Strip the identically zero reference and compress each group separately.
        chunks.append(b64(zlib.compress(np.asarray(fields, dtype="<i2").tobytes(), 4)))
        fields.clear()

    for n, ((name, row), (a, b), values) in enumerate(
        zip(annotations(), split["pairs"], predictions(), strict=True)
    ):
        assert name == names[n]
        u, v = [
            (np.array(row[k + "_kps"]) + 0.5) / row[k + "_imsize"][:2]
            for k in ["src", "trg"]
        ]
        sizes = row["trg_imsize"][:2]
        box = np.array(row["trg_bndbox"])
        span = max(box[2:] - box[:2])
        for j, x in enumerate(values):
            np.testing.assert_array_equal(dist[j, :, i : i + len(u)], errors(row, x))
        payload.append(
            [
                name,
                a,
                b,
                u.tolist(),
                v.tolist(),
                sizes,
                int(span),
                n,
                hide(photos[a], n % 4)[0, (n % 4) * 32].tolist(),
                flags[n].tolist(),
                bool(fresh[n]),
            ]
        )
        fields.append(np.rint(values[:, 1:] * 64))
        if len(fields) == 128:
            flush()
        i += len(u)
    if fields:
        flush()
    assert i == dist.shape[2]
    return {"images": pictures, "pairs": payload, "methods": METHODS, "chunks": chunks}


def write():
    out = CACHE / "matches.html"
    template = Path(__file__).with_name("matches.html").read_text()
    out.write_text(
        template.replace("@DATA@", json.dumps(pack(), separators=(",", ":")))
    )
    print(out, out.stat().st_size)


if __name__ == "__main__":
    write()
