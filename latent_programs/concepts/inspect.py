"""Portable, data-free viewer for the frozen study."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from knowledge.render import decoder

from .data import CACHE
from .decode import latent, project, quantized
from .model import OUT, Learner


def thumbnails(names):
    m = Learner()
    directions = project(np.stack([m.compile(w) for w in names]))
    result = {}
    for w, d in zip(names, directions):
        pair = []
        for sign in (2.5, -2.5):
            pixels = decoder().decode(latent(quantized(d, sign)))
            stream = io.BytesIO()
            Image.fromarray(pixels).save(stream, format="JPEG", quality=79)
            pair.append(base64.b64encode(stream.getvalue()).decode())
        result[w] = pair
    return result


def build():
    def load(name):
        return json.loads((OUT / (name + ".json")).read_text())

    study = load("study")
    categories = load("masks")["all"]
    bindings = load("bindings")
    terms = {domain: {} for domain in study}
    with (OUT / "terms.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["noun"] and row["initial"] >= 8:
                terms[row["domain"]][row["word"]] = row
    for domain, values in terms.items():
        if len(values) != study[domain]["primary"]["terms"]:
            raise ValueError("incomplete evaluation ledger")
    data = {
        "overall": {k: v["primary"] for k, v in study.items()},
        "terms": terms,
        "masks": categories,
        "pairs": bindings,
        "traces": load("traces"),
        "decoded": thumbnails(sorted(set().union(*terms.values()))),
    }
    html = (
        Path(__file__)
        .with_name("report.html")
        .read_text()
        .replace(
            "/*REPORT*/",
            json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"),
        )
    )
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "report.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    print(build())
