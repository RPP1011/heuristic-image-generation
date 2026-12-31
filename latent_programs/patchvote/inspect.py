"""Build the offline layer comparison from the first six trials and archived scores."""

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

from discovery.review import tasks
from pigments.report import label, sheet

from .data import CACHE, ROOT
from .decode import LAYERS, WORDS
from .readout import evaluate
from .studio import TITLES

HEADERS = ["Full scene", "Background only", "Subjects on gray", "Shuffled material"]


def examples():
    examples = []
    with np.load(ROOT / "decoded.npz") as f:
        idx = f["keys"]
        positions = f["centers"]
        values = f["values"]
    for key, (_, terms, seed) in list(tasks().items())[:6]:
        mask = idx == key
        assert mask.sum() == len(terms[::2])
        images = []
        for j in range(len(TITLES)):
            p = CACHE / "layers" / f"{key}-{j}.png"
            images.append(base64.b64encode(p.read_bytes()).decode())
        examples.append(
            {
                "id": key,
                "terms": terms[::2],
                "label": " ".join(terms),
                "seed": seed,
                "images": images,
                "centers": positions[mask].tolist(),
                "scores": values[mask].tolist(),
            }
        )
    return examples


def summary(items):
    page, pen = sheet(
        1090,
        1898,
        "Which cues survive decoding?",
        "Memory generator    /    First six prompts in frozen order    /    All subjects keep their original positions and scale.",
    )
    for j, title in enumerate(HEADERS):
        label(pen, 32 + 256 * j, 85, title, 16, True)
    for i, r in enumerate(items):
        y = 121 + 292 * i
        label(
            pen,
            32,
            y,
            r["id"] + "    /    " + r["label"] + "    /    seed " + str(r["seed"]),
            15,
            True,
        )
        page.paste(Image.open(CACHE / "layers" / (r["id"] + "-2.png")), (32, y + 24))
    page.save(ROOT / "layers.png")


def main():
    items = examples()
    summary(items)
    report = evaluate()
    assert report == json.loads((ROOT / "readout.json").read_bytes())
    data = {
        "words": WORDS,
        "examples": items,
        "methods": TITLES,
        "layers": HEADERS,
        "report": report,
    }
    assert report["all"]["layers"] == LAYERS
    template = Path(__file__).with_name("inspect.html").read_text()
    (ROOT / "layers.html").write_text(
        template.replace(
            "/*DATA*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
        )
    )


if __name__ == "__main__":
    main()
