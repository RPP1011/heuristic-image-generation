"""Use the other seven panels in the same prompt set as negative controls."""

import sys
from io import BytesIO
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageOps

from dream_manual.studio import PLATES, REFERENCES, save

from .pandas import locate
from .study import read


def check(root, pdf):
    p = read(root / "guided/head_template.json")
    results = {}
    with fitz.open(pdf) as doc:
        for name, (idx, _, _) in zip(PLATES, REFERENCES, strict=True):
            a = Image.open(BytesIO(doc.extract_image(idx)["image"])).convert("RGB")
            a = np.array(ImageOps.contain(a, (545, 545)))
            # Negatives get the whole frame, with no suppression.
            best = locate(a, p, exclude_seed=(name == "canopy"))[0]
            print(name, best, flush=True)
            results[name] = best
    save(root / "guided/search-control.json", results)


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
