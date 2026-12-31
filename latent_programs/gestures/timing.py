"""Compare pre-quantization background pixels to all individual projections."""

import json
from time import process_time

import cv2
import numpy as np

from affinity.generate import plan
from discovery.geometry import basis, paint
from discovery.review import tasks
from discovery.tiles import tile_grid

from .generate import ROOT

if __name__ == "__main__":
    cv2.setNumThreads(1)
    bank = basis()[0]
    records = {}
    for k, (_, terms, seed) in list(tasks().items())[:24]:
        z = plan(" ".join(terms), seed)
        g = z["groups"][0]
        a = np.full((256, 256, 3), z["background"], dtype="f")
        b = a.copy()
        start = process_time()
        for node in g["parts"]:
            paint(a, g, node, {}, bank)
        t = process_time()
        assert tile_grid(b, g, {}, bank)
        dt = process_time()
        count = int((a != b).sum())
        print(k, count, abs(a - b).max(), round((t - start) / (dt - t), 1), flush=True)
        records[k] = [count, t - start, dt - t]
        assert count == 0
    (ROOT / "tiles.json").write_text(json.dumps(records, indent=1) + "\n")
