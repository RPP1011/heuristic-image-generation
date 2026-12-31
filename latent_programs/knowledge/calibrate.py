"""Prepare additive Brier statistics. Only aggregate numbers leave the cache."""

import hashlib
import json
import sqlite3

import numpy as np

from .fetch import digest
from .model import NAMES, Knowledge, conceal
from .observations import DB, FIELDS, ROOT, reserved, rows


def describe(model, examples):
    stats = {}
    for i, field in enumerate(FIELDS):
        valid = [e for e in examples if e.values[i] >= 0]
        if not valid:
            raise ValueError(f"no calibration data for {field}")
        gram = np.zeros((len(NAMES), len(NAMES)))
        rhs = np.zeros(len(NAMES))
        for start in range(0, len(valid), 1024):
            batch = valid[start : start + 1024]
            v = model.hypotheses(field, batch)
            x = v.transpose(1, 0, 2).reshape(len(NAMES), -1)
            gram += x @ x.T
            rhs += v[np.arange(len(batch)), :, [e.values[i] for e in batch]].sum(0)
        stats[field] = {
            "n": len(valid),
            "gram": gram.round(8).tolist(),
            "rhs": rhs.round(8).tolist(),
        }
    return stats


def main():
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    model = Knowledge()

    def visible(fold):
        return [conceal(e) for e in rows(db, fold) if not reserved(e.word)]

    model.observe(visible("fit"))
    sample = visible("calibrate")
    assert model.sources.isdisjoint(e.source for e in sample)
    data = json.dumps(
        describe(model, sample), separators=(",", ":"), allow_nan=False
    ).encode()
    (ROOT / "statistics.json").write_bytes(data)
    (ROOT / "statistics.manifest").write_text(digest(DB))
    print(
        len(model.sources),
        len(model.words) - 1,
        len(sample),
        hashlib.sha256(data).hexdigest(),
    )


if __name__ == "__main__":
    main()
