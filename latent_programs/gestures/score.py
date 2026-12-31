"""Open annotations only for the seven frozen choices."""

import json
from collections import defaultdict

import numpy as np

from contours.score import main
from discovery.hidden import interval

from .data import OUT

if __name__ == "__main__":
    main(OUT)
    by_image = defaultdict(list)
    for uid, word, rows in json.loads((OUT / "matches.json").read_text()):
        by_image[uid].append(np.asarray(rows)[:, 0] < 0.1)
    vals = np.stack([np.mean(v, 0) for v in by_image.values()])
    with np.load(OUT / "proposals.npz") as f:
        chosen = f["scores"].argmax(1)
        counts = np.bincount(chosen, minlength=len(f["candidates"]))
        extra = {
            "choices": dict(
                zip(f["candidates"].tolist(), counts.tolist(), strict=True)
            ),
            "under_tenth": dict(
                zip(f["methods"].tolist(), interval(vals), strict=True)
            ),
            "difference": dict(
                zip(f["methods"].tolist(), interval(vals[:, [-1]] - vals), strict=True)
            ),
        }
    (OUT / "tails.json").write_text(json.dumps(extra, indent=1) + "\n")
    print(extra["choices"])
