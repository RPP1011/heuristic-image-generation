"""Freeze the program, reveal new vocabulary, then measure retention and surprise."""

import json
import sqlite3
from collections import defaultdict

import numpy as np

from .model import Knowledge, conceal, losses
from .observations import DB, FIELDS, reserved, rows
from .study import OUT, interval, mean_by_type, nouns


def scores(model, field, sample):
    index = list(FIELDS).index(field)
    return np.concatenate(
        [
            losses(model.batch(field, batch), [e.values[index] for e in batch])
            for j in range(0, len(sample), 1024)
            for batch in [sample[j : j + 1024]]
        ]
    )


def main():
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    final = Knowledge.load(OUT / "memory.npz")
    initial = list(rows(db, "fit"))
    later = list(rows(db, "revision"))
    masked = Knowledge(final.program)
    masked.observe(conceal(e) for e in initial if not reserved(e.word))
    assert not any(reserved(w) for w in masked.words if w)
    first = Knowledge(final.program)
    first.observe(initial)
    lex = nouns()
    test = [e for fold in ("test", "external") for e in rows(db, fold) if e.word in lex]
    assert final.sources.isdisjoint(e.source for e in test)
    report = {}
    for i, f in enumerate(FIELDS):
        # Tag challenged words from revision evidence alone. A challenge is
        # a worse prediction than a uniform distribution over the outcome bins.
        updates = [e for e in later if e.word in lex and e.values[i] >= 0]
        surprise = scores(first, f, updates)
        challenged = {
            e.word for e, l in zip(updates, surprise) if l > np.log2(FIELDS[f])
        }
        report[f] = {}
        for domain in ("coco", "open", "ovis"):
            items = [
                e
                for e in test
                if e.values[i] >= 0 and e.source.startswith(domain + "/")
            ]
            if not items:
                continue
            partitions = defaultdict(list)
            for j, e in enumerate(items):
                if e.word not in first.words:
                    continue
                partitions["new_type" if reserved(e.word) else "retained"].append(j)
                if e.word in challenged:
                    partitions["challenged"].append(j)
            units = np.array([e.source for e in items])
            vals = {
                name: scores(m, f, items)
                for name, m in [
                    ("unseen", masked),
                    ("first", first),
                    ("revised", final),
                ]
            }
            report[f][domain] = {}
            for group, ids in partitions.items():
                names, idx = np.unique(
                    [items[j].word for j in ids], return_inverse=True
                )
                summary = {
                    "types": len(names),
                    "events": len(ids),
                    "sources": len(set(units[ids])),
                    "bits": {
                        k: float(mean_by_type(v[ids], idx)) for k, v in vals.items()
                    },
                    "gain_on_reveal": interval(
                        (vals["unseen"] - vals["first"])[ids], units[ids], idx
                    ),
                    "gain_on_update": interval(
                        (vals["first"] - vals["revised"])[ids], units[ids], idx
                    ),
                }
                report[f][domain][group] = summary
    (OUT / "acquisition.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
