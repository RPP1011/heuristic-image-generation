"""Package scene JSON files and an offline viewer with separate JPEG reference thumbnails."""

import argparse
import base64
import gzip
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .measure import DATA, FRAMES, pairs

BASE = Path(__file__).resolve().parent
DOCS = BASE.parents[1] / "docs"


def encode(data):
    return base64.b64encode(data).decode("ascii")


def export(dest, frames=False):
    root = FRAMES if frames else DATA
    dest.mkdir(parents=True, exist_ok=True)
    pairs(dest / "pairs.png", frames)
    scores = json.loads((root / "scores.json").read_bytes())
    inputs = []
    with ZipFile(dest / "scenes.zip", "w", ZIP_DEFLATED, compresslevel=6) as zipfile:
        zipfile.write(root / "scores.json", "scores.json")
        for row in scores:
            name = row["id"] + "-" + row["word"]
            scene = (root / (name + ".json")).read_bytes()
            assert len(scene) == row["bytes"]
            zipfile.writestr("scenes/" + name + ".json", scene)
            jpg = BytesIO()
            with Image.open(root / (name + ".rgb.png")) as image:
                image.save(jpg, format="JPEG", quality=85)
            inputs.append([row, encode(jpg.getvalue()), json.loads(scene)])
    # Include the same ES modules that rendered the scores. The data block
    # is separate from the code, compressed only for the download.
    imports = {}
    for name in ["renderer", "codec", "patterns"]:
        source = (DOCS / (name + ".mjs")).read_text()
        for dep in ["codec", "patterns"]:
            source = source.replace(f'from "./{dep}.mjs"', f'from "{dep}"')
        imports[name] = "data:text/javascript;base64," + encode(source.encode())
    payload = json.dumps(inputs, separators=(",", ":")).encode()
    page = (
        (BASE / "viewer.html")
        .read_text()
        .replace("__IMPORTS__", json.dumps({"imports": imports}))
    )
    (dest / "inspector.html").write_text(
        page.replace(
            "__ROWS__", encode(gzip.compress(payload, compresslevel=4, mtime=0))
        )
    )
    print("Packed", len(inputs), "programs in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames", action="store_true")
    args = parser.parse_args()
    export(args.destination, args.frames)
