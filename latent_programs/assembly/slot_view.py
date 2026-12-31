"""Build a self-contained table inspector from the published 20-byte program."""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .fetch import ROOT
from .local import FILE, Local
from .local_board import REPORT
from .range_program import decode
from .range_words import unpack
from .render import ANGLES, view
from .slots import Graph

DEST = ROOT / "slots.html"


def frames(points, selected):
    uris = []
    for j in range(len(ANGLES)):
        img = Image.fromarray(view(points, j, selected)[0]).crop((20, 34, 108, 104))
        data = io.BytesIO()
        img.save(data, "PNG")
        uris.append(
            "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        )
    return uris


def scene():
    trace = json.loads(REPORT.read_text())
    if hashlib.sha256(FILE.read_bytes()).hexdigest() != trace["weights_sha256"]:
        raise ValueError("The published trace requires the matching local weights.")
    with np.load(FILE) as weights:
        model = Local(weights)
    raw = bytes.fromhex(trace["program"]["after"])
    records, _ = unpack(raw)
    former, _ = unpack(bytes.fromhex(trace["program"]["before"]))
    xyz, ids = decode(model, raw)
    assert np.array_equal(former[:, :6], records[:, :6])
    assert np.array_equal(records[:, 6], [16, 16, 49, 16, 16])
    supports = np.flatnonzero(records[:, 6] == 16).tolist()
    root, links = trace["pose"]["root"], trace["pose"]["links"]
    pivots = {link["child"]: link["pivot"] for link in links}
    assert root == 2 and all(l["parent"] == root for l in links)
    parts = []
    for k, row in enumerate(records):
        parts.append(
            {
                "id": k,
                "type": int(row[-1]),
                "bounds": row[:6].reshape(2, 3).T.tolist(),
                "count": int(np.sum(ids == k)),
                "before": int(former[k, -1]),
                "pivot": pivots.get(k),
            }
        )
    graph = Graph(model, raw)
    states = {}
    for k in supports:
        states[str(k)] = graph.edit(path=(k,))
        assert list(graph.occurrences[(k,)].pivot) == pivots[k]
        assert np.array_equal(states[str(k)][1], ids == k)
    states["all"] = graph.edit(type_id=16)
    states[str(root)] = (xyz, ids == root)
    renders = {}
    for key, (changed, mask) in states.items():
        shifted = np.any(changed != xyz, axis=1)
        assert np.array_equal(shifted, mask & (ids != root))
        renders[key] = {
            "before": frames(xyz, mask),
            "after": frames(changed, mask),
            "moved": int(shifted.sum()),
            "selected": int(mask.sum()),
        }
    assert renders["0"]["moved"] == trace["moved"]
    return {
        "records": parts,
        "program": raw.hex(),
        "root": root,
        "supports": supports,
        "render": renders,
        "angles": ANGLES,
        "examples": trace["training_16"],
        "weights": len(model.bank),
        "rotation": trace["pose"]["spin"]["hex"],
        "points": len(ids),
        "row": trace["row"],
    }


def build():
    data = scene()
    source = Path(__file__).with_suffix(".html").read_text()
    assert source.count("__DATA__") == 1
    ROOT.mkdir(parents=True, exist_ok=True)
    DEST.write_text(
        source.replace(
            "__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)
        )
    )
    print(DEST, DEST.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
