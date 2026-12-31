"""Export the geometry editor or render one hand-authored program."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .corpus import CACHE, OUT
from .generate import vocabulary
from .geometry import basis, decode, examples


def samples(seed, count):
    rng = np.random.default_rng(seed)
    choices = []
    for _ in range(count):
        choices.append(
            [
                int(rng.choice(2, p=[0.6, 0.4])),
                float(rng.uniform(0.95, 1.08)),
                rng.integers(-1, 2, 3).tolist(),
                int(rng.integers(-4, 5)),
                *rng.uniform(0.95, 1.05, 2).tolist(),
            ]
        )
    return [
        choices,
        (128 + rng.integers(-5, 6, 2)).tolist(),
        float(rng.normal()),
        float(rng.uniform(0.42, 0.8)),
    ]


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
    words = vocabulary()
    payload["language"] = {
        "names": list(words),
        "params": base64.b64encode(np.stack(list(words.values())).tobytes()).decode(),
        "seeds": [[samples(i, j) for j in (1, 2)] for i in range(256)],
        "angles": json.loads((OUT / "spatial.json").read_text()),
    }
    page = page.replace("__WORDPLAN__", Path("discovery/wordplan.js").read_text())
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
