"""Offline visual report. Optionally include private validation examples from the run."""

import base64
import json
from pathlib import Path

import numpy as np

from codec import encode, normalize, render
from vocabulary import RUN, books, decode, expand

ROOT = RUN.parent


def pixels(x):
    return base64.b64encode(x.round().clip(0, 255).astype("uint8").tobytes()).decode()


def glyphs(x):
    return pixels(128 + 53 * x)


def revision(i):
    archive = np.load(RUN / f"revision{i}.npz")
    levels = [np.load(RUN / "book.npy")]
    for j in range(1, 4):
        levels.append(expand(levels[-1], archive[f"g{j}"]))
    return levels, normalize(archive["residual"])


def images(directory, base):
    crops = np.load(directory / "patches.npz")
    raw = np.load(directory / "examples.npz")
    other = np.load(directory / "extra.npz")
    val = np.load(RUN / "evolution_scores.npz")
    summaries = []
    for t, im in enumerate(raw["original"]):
        photos = {
            "source": pixels(im),
            "original": pixels(render(encode(im[None], base[0]), base[0])),
        }
        for j in range(7):
            if j < 4:
                key, source, levels, second = f"g{j}", raw, base[: j + 1], None
            else:
                key, source = f"r{j - 3}", other
                levels, second = revision(j - 3)
            name = key + "_" + str(t)
            bits = "".join(
                map(str, np.unpackbits(source[name])[: int(source[name + "_size"])])
            )
            rec = decode(bits, levels, residual=second)
            photos[key] = pixels(rec)
        summaries.append([int(val["ids"][t]), photos])
    return {
        "scenes": summaries,
        "patches": {
            k: [pixels(v) for v in crops[k]]
            for k in crops.files
            if not k.endswith("_ids")
        },
    }


def build(directory=None):
    base = books()
    rules = np.load(RUN / "vocabulary.npz")
    usage = np.array(json.loads((RUN / "evolution.json").read_text())["usage"]["g3"])[
        :, :256
    ]
    data = {
        "tiles": list(map(glyphs, base)),
        "usage": usage.tolist(),
        "rules": [None] + [rules[f"g{i}"].tolist() for i in range(1, 4)],
        "residual": [glyphs(base[0])] + [glyphs(revision(i)[1]) for i in range(1, 4)],
    }
    if directory:
        data.update(images(directory, base))
    (ROOT / "evolution.html").write_text(
        (ROOT / "evolution_view.html")
        .read_text()
        .replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
