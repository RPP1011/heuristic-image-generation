"""Compare full scenes, estimated support and retrospective source shares offline."""

import json
from base64 import b64decode, b64encode
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from contours.generate import draw
from discovery.review import SET, tasks
from recurrence.data import ROOT as PREVIOUS

from .data import CACHE, FIXED, ROOT
from .fit import METHODS
from .studio import TITLES


def bank(folder):
    rows = defaultdict(list)
    records = {}
    for stem in ("fit", "lessons-evidence"):
        with np.load(ROOT / (stem + ".npz")) as f:
            for w, k, g, r in zip(
                f["words"], f["ids"], f["rank"], f["components"], strict=True
            ):
                records[w, k] = [float(g[0]), *r.tolist()]

    for name in ("base", "lessons"):
        entries = json.loads((folder / (name + "-sources.json")).read_bytes())
        with np.load(folder / (name + ".npz")) as f:
            states = f["params"]
            for w, state in zip(f["words"], states, strict=True):
                entry = entries[w][len(rows[w])]
                mask = state[..., 7] >= 16
                assert mask.shape == (48, 48)
                rows[w].append(
                    {
                        "mask": b64encode(np.packbits(mask).tobytes()).decode(),
                        "regions": entry["regions"],
                        "sources": entry["sources"],
                        "features": [records[w, k] for k in entry["sources"]],
                        "priorities": entry.get("priority"),
                    }
                )
    return rows


def payload():
    keys = {(t[0], s): k for k, (kind, t, s) in tasks().items() if kind != "pair"}
    maps = json.loads((ROOT / "maps.json").read_bytes())
    trace = json.loads((ROOT / "evaluation.json").read_bytes())
    paths = [PREVIOUS, FIXED, ROOT]
    words = []
    with ExitStack() as stack:
        files = [stack.enter_context(ZipFile(p / "images.zip")) for p in paths]
        banks = list(map(bank, paths))
        for w in SET["words"] + list(SET["lessons"]):
            draws = [draw(w, s, 0, banks[0][w])[0] for s in SET["seeds"]]
            images = []
            poses = []
            for k, f, b in zip(METHODS, files, banks, strict=True):
                images.append(
                    [
                        b64encode(f.read(keys[w, s] + ".png")).decode()
                        for s in SET["seeds"]
                    ]
                )
                for i, p in enumerate(b[w]):
                    row = maps[w][k][i]
                    assert row["pixels"] == int(
                        np.count_nonzero(
                            np.unpackbits(
                                np.frombuffer(b64decode(p["mask"]), dtype=np.uint8)
                            )
                        )
                        * 16
                    )
                    p["agreement"] = (
                        None
                        if row["detail"] is None
                        else [r[0] for r in row["detail"][1]]
                    )
                    p["shares"] = trace[w][k][i]["values"][8:12] if w in trace else None
                poses.append(b[w])
            words.append({"word": w, "draws": draws, "images": images, "poses": poses})
    assert len(words) == 80
    return {"words": words, "seeds": SET["seeds"], "titles": TITLES}


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "poses.html"
    template = Path(__file__).with_name("poses.html").read_text()
    path.write_text(
        template.replace("@PAYLOAD@", json.dumps(payload(), separators=(",", ":")))
    )
    print(path, path.stat().st_size)


if __name__ == "__main__":
    build()
