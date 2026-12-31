"""Offline inspection of all test fields, graph decisions and generated terms.

Source previews stay in the local cache. No evaluation truth is displayed
or consumed. A web preview uses lossy compression for photographs and a
fixed signed scale for the field, and retains all predicted binary masks.
"""

import base64
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from discovery.review import SET, tasks

from .data import CACHE, ROOT


def b64(data):
    return base64.b64encode(data).decode()


def build():
    cv2.setNumThreads(1)
    photos = {}
    queries = {}
    with np.load(ROOT / "proposals.npz") as f:
        for uid, word, fields, heat in zip(
            f["ids"].tolist(), f["names"].tolist(), f["fields"], f["heat"], strict=True
        ):
            if uid not in photos:
                rgb = cv2.imread(str(CACHE / (uid + ".png")))
                ok, jpg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 86])
                assert ok
                photos[uid] = b64(jpg)
                queries[uid] = {}
            assert word not in queries[uid]
            values = np.rint(heat.astype("f") / 96 + 128).clip(0, 255).astype("uint8")
            queries[uid][word] = [b64(values.tobytes()), b64(fields.tobytes())]
    lookup = {(t[0], s): k for k, (kind, t, s) in tasks().items() if kind != "pair"}
    words = SET["words"] + list(SET["lessons"])
    with ZipFile(ROOT / "images.zip") as arc:
        outputs = {
            w: [b64(arc.read(lookup[w, s] + ".png")) for s in SET["seeds"]]
            for w in words
        }
    data = {
        "photos": photos,
        "queries": queries,
        "images": outputs,
        "seeds": SET["seeds"],
        "lessons": list(SET["lessons"]),
    }
    assert set(outputs) == {w for d in queries.values() for w in d}
    html = Path(__file__).with_name("fields.html").read_text()
    path = CACHE / "fields.html"
    path.write_text(
        html.replace(
            "/*DATA*/", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    print(len(photos), sum(map(len, queries.values())), path)


if __name__ == "__main__":
    build()
