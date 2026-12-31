"""Equal-weight aggregate moments per multiply narrated training image."""

import json

import numpy as np
import orjson

from contours.stage import CACHE as SPEECH
from quality.data import targets

from .data import OUT
from .speech import COLUMNS, training


def main():
    spec = targets()
    allowed = set(spec["words"])
    data = orjson.loads((SPEECH / "fit.json").read_bytes())
    assert set(data) == set(spec["train"])
    counts = {}
    moments = []
    for uid, rows in data.items():
        if len(rows) < 2:
            continue
        batch = training(rows, allowed)
        if not len(batch):
            continue
        counts[uid] = [len(batch), int(batch[:, -1].sum())]
        moments.append(batch.T @ batch / len(batch))
    doc = {"columns": COLUMNS, "moment": np.mean(moments, 0).round(9).tolist()}
    (OUT / "moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(len(counts), np.sum(list(counts.values()), 0))


if __name__ == "__main__":
    main()
