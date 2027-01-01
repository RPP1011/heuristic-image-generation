"""Re-encode the same full photographs with only bounded structural parameters."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from vocab_evidence.features import unpad

from .catalog import ROOT, compact
from .cli import save
from .library import Library
from .observe import Observer, frame, read_image
from .room_study import sample
from .structure import infer_structure


def init():
    global lib, reader
    lib = Library()
    reader = Observer(lib)


def cases(job):
    uid, dest = job
    src = (
        ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png"
        if uid != "pandas"
        else dest / "pandas.png"
    )
    rgb = read_image(src)
    z, m = reader.encode(rgb)
    save(dest / str(uid), lib, z, decisions=m)
    im, offset = frame(unpad(rgb))
    row = {
        "uid": uid,
        "bytes": len(compact(z).encode()),
        "structure": z["structure"],
        "names": [r["concept"] for r in z["instances"]],
    }
    if not z["instances"]:
        # Geometry extractor in isolation. Do not infer tag evidence a second time.
        for name, change in [("inverted", 255 - im), ("mirror", im[:, ::-1].copy())]:
            row[name] = infer_structure(change, offset, np.ones(im.shape[:2], bool))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    opt = parser.parse_args()
    opt.folder.mkdir(parents=True, exist_ok=True)
    indoor, other = sample()
    ids = indoor + other
    if (opt.folder / "pandas.png").exists():
        ids += ["pandas"]
    with Pool(opt.workers, initializer=init) as pool:
        results = list(pool.imap(cases, [(uid, opt.folder) for uid in ids]))
    (opt.folder / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    for sub in [results[:18], results[18:36]]:
        print(
            len(sub),
            np.median([s["bytes"] for s in sub]),
            sum(not r["structure"] for r in sub),
            sum(bool(r["names"]) for r in sub),
        )
