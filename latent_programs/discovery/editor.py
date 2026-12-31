"""Export the geometry editor or render one hand-authored program."""

import argparse
import json
from pathlib import Path

from PIL import Image

from .corpus import CACHE
from .geometry import basis, decode, examples


def export():
    cache = CACHE / "geometry-editor.html"
    cache.parent.mkdir(parents=True, exist_ok=True)
    page = Path("discovery/editor.html").read_text()
    bank, book = basis()
    payload = {
        "cases": examples(),
        "bank": bank.flatten().tolist(),
        "book": book.flatten().tolist(),
    }
    extra = CACHE / "demos.json"
    if extra.exists():
        payload["cases"].update(json.loads(extra.read_text()))
    # Reuse the existing browser implementation of the frozen residual codec.
    studio = Path("assemblies/studio.html").read_text()
    tile = studio[
        studio.index(" const rgba=") : studio.index("let state,uri;")
    ].replace("192", "side")
    page = page.replace("__CODEC__", tile).replace(
        "__PAYLOAD__", json.dumps(payload, separators=(",", ":"))
    )
    cache.write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path)
    parser.add_argument("--png", type=Path, default=Path("edited.png"))
    args = parser.parse_args()
    if args.state:
        Image.fromarray(decode(json.loads(args.state.read_text()))).save(args.png)
    else:
        export()
