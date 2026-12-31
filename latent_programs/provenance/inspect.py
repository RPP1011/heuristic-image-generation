"""Make a self-contained gallery for the audit. Nothing is sent to a server."""

import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from contours.generate import draw
from discovery.review import SET, tasks
from layout.data import ROOT as LAYOUT

from .evaluate import COLUMNS
from .trace import CACHE, ROOT


def build():
    records = json.loads((ROOT / "evaluation.json").read_text())
    manifest = json.loads((LAYOUT / "manifest.json").read_text())
    index = {(tuple(t), s): key for key, (_, t, s) in tasks().items()}
    panels = []
    with ZipFile(LAYOUT / "images.zip") as z:

        def entry(terms, seed):
            name = index[tuple(terms), seed]
            image = z.read(name + ".png")
            assert hashlib.sha256(image).hexdigest() == manifest[name]["sha256"]
            subjects = []
            for w in terms[::2]:
                modes = records[w]["regrouped"]
                j = draw(w, seed, 0, modes)[0]
                subjects.append(
                    {
                        "term": w,
                        "mode": j + 1,
                        "stats": dict(zip(COLUMNS, modes[j]["values"], strict=True)),
                    }
                )
            return {
                "key": name,
                "title": " ".join(terms),
                "seed": seed,
                "subjects": subjects,
                "png": base64.b64encode(image).decode(),
            }

        for w in sorted(SET["words"]):
            panels.append([entry([w], s) for s in SET["seeds"]])
        for i in range(0, len(SET["pairs"]), 2):
            pair = SET["pairs"][i : i + 2]
            assert pair[0][3] == pair[1][3] and pair[0][0] != pair[0][2]
            panels.append([entry([a, r, b], s) for a, r, b, s in pair])
    assert len(panels) == 164
    assert len({row["key"] for group in panels for row in group}) == 456
    page = Path(__file__).with_name("gallery.html").read_text()
    payload = json.dumps(panels, separators=(",", ":")).replace("<", "\\u003c")
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "gallery.html"
    path.write_text(page.replace("/*DATA*/", payload))
    return path


if __name__ == "__main__":
    print(build())
