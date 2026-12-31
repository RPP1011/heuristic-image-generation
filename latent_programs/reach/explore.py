"""Offline inspection of each forecast with optional evaluation readout."""

import argparse
from base64 import b64encode
from pathlib import Path

import numpy as np
import orjson

from .propose import ARCHIVE, METHODS, PANELS, ROOT


def export(out):
    cases = {}
    meta = orjson.loads((ROOT / "references.json").read_bytes())["terms"]
    with np.load(ROOT / "memory.npz") as f:
        bank = f["ids"]
    for w, d in meta.items():
        cases[w] = {"rival": d["rival"], "ids": bank[d["word"]].tolist(), "rows": []}
    for split, shard in zip(PANELS, [13, 16, 14], strict=True):
        results = {
            (k, w): [round(row[0] * 100, 2) for row in records]
            for k, w, _, _, _, records, *_ in orjson.loads(
                (ROOT / (split + "-matches.json")).read_bytes()
            )
        }
        path = split + ".npz"
        with np.load(ROOT / path) as f, np.load(ARCHIVE / path) as g:
            assert f["methods"].tolist() == METHODS
            arrays = f["ids"], f["names"], g["fields"][:, 0], f["added"]
        for k, w, before, after in zip(*arrays, strict=True):
            bits = b64encode(before.tobytes() + after.tobytes()).decode()
            cells = int(np.unpackbits(before).sum())
            count = int(np.unpackbits(after[0]).sum())
            cases[str(w)]["rows"].append(
                [str(k), shard, cells, count, bits, results.get((k, w))]
            )
    html = Path(__file__).with_name("explore.html").read_text()
    data = orjson.dumps(cases, option=orjson.OPT_SORT_KEYS).decode()
    assert "<" not in data
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(html.replace("/*DATA*/", data))
    print(out.resolve(), sum(len(d["rows"]) for d in cases.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("cache/reach/inspector.html"))
    export(p.parse_args().out)
