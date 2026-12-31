"""Pack an offline prompt compiler. Contains weights, no cached renderings."""

import base64
import json
from pathlib import Path

import numpy as np

from .generate import dictionary, weights


def seed_row(seed, j):
    r = np.random.default_rng([seed, j])
    return [
        int(r.choice(3, p=[0.55, 0.30, 0.15])),
        float(r.uniform(-0.6, 0.6)),
        int(r.integers(2)),
        float(r.uniform(1.35, 1.7)),
    ]


def pack():
    vocab, params, links = weights(True)

    def b64(x):
        return base64.b64encode(x.tobytes()).decode()

    payload = {
        "words": list(vocab),
        "params": b64(params),
        "links": b64(links),
        "patterns": b64(dictionary()),
        "book": b64(np.load("run/book.npy").astype("<f4")),
        "seeds": [[seed_row(seed, j) for j in range(2)] for seed in range(256)],
    }
    data = json.dumps(payload, separators=(",", ":"))
    page = Path("assemblies/studio.html").read_text().replace("__PAYLOAD__", data)
    out = Path("cache/assemblies/studio.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(out.stat().st_size)


if __name__ == "__main__":
    pack()
