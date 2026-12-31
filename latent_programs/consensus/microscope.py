"""Read actual per-pose weights, signed motifs and each adjacent cell's votes."""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np

from discovery.review import SET
from quality.data import BASE

from .data import CACHE, ROOT
from .generate import vocabulary
from .sites import surface, unpack
from .weights import shared


def encode(a):
    return b64encode(a.tobytes()).decode()


def data():
    shapes = vocabulary()
    metadata = json.loads((ROOT / "base-sources.json").read_bytes()) | json.loads(
        (ROOT / "lessons-sources.json").read_bytes()
    )
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    bank = shared()[0]
    out = {
        "motifs": bank.round(7).tolist(),
        "links": encode(links.astype("<f4")),
        "words": {},
    }
    with (
        np.load(ROOT / "sites.npz") as sites,
        np.load(ROOT / "without-votes.npz") as alt,
    ):
        for w, modes in sorted(shapes.items()):
            poses = out["words"][w] = []
            for k, (state, _, ids) in enumerate(modes):
                field = np.full((192, 192), 4, "u1")
                active = surface(shapes, w, k)
                known = [False] * 3
                if w in SET["words"]:
                    hits, known = unpack(sites, "isolated", w, k, active)
                    if any(known):
                        field[active] = hits.sum(0)
                row = metadata[w][k]
                poses.append(
                    {
                        "state": encode(state),
                        "labels": encode(ids.astype("<u2")),
                        "other": encode(alt[w][k]),
                        "support": encode(field),
                        "known": known,
                        "ids": row["sources"],
                        "shares": np.round(row["band_means"], 5).tolist(),
                    }
                )
    return out


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    info = data()
    template = Path(__file__).with_name("microscope.html").read_text()

    def write(p):
        p.write_text(
            template.replace("DATA_HERE", json.dumps(info, separators=(",", ":")))
        )
        print(p, p.stat().st_size)

    write(CACHE / "weights.html")
    info["words"] = {w: info["words"][w] for w in list(info["words"])[:4]}
    write(ROOT / "weights.html")


if __name__ == "__main__":
    run()
