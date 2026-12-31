"""Training uses inferred supports only. Hold out all three sources of each pose."""

import json

import cv2
import numpy as np

from recurrence.data import ROOT as PRIOR
from recurrence.propose import support

from .data import ROOT
from .model import ACTIVE, COLUMNS, SCALE, features, normalize, reflect


def examples(phase):
    stem = "base" if phase == "fit" else "lessons"
    scores = json.loads((PRIOR / (phase + "-scores.json")).read_bytes())
    triples = json.loads((PRIOR / (stem + "-sources.json")).read_bytes())
    if phase == "lessons":
        spec = json.loads((PRIOR.parent / "discovery/challenge.json").read_bytes())[
            "lessons"
        ]
        assert set(spec) == set(scores)
        assert all(set(s) == set(spec[w]) and len(s) == 8 for w, s in scores.items())
    for word, rows in sorted(triples.items()):
        masks = {
            uid: normalize(np.load(support(uid, word))) for uid in sorted(scores[word])
        }
        yield word, masks, rows


def run():
    cv2.setNumThreads(1)
    moments = []
    log = {}
    for word, masks, rows in examples("fit"):
        parts = []
        for row in rows:
            ids = row["sources"]
            assert len(set(ids)) == 3
            triple = reflect(np.stack([masks[k] for k in ids]))
            x = features(triple)[ACTIVE].astype(float)
            unseen = [t for k, t in masks.items() if k not in ids]
            assert unseen
            y = reflect(np.mean(unseen, 0))[ACTIVE]
            both = np.column_stack((x, y))
            parts.append(both.T @ both / len(both))
        log[word] = {
            "photos": list(masks),
            "triples": len(parts),
            "other_per_pose": len(masks) - 3,
        }
        moments.append(np.mean(parts, 0))
    assert len(log) == 64
    total = np.mean(moments, 0)
    upper = total[np.triu_indices(len(total))]
    doc = {
        "columns": COLUMNS,
        "scale": SCALE,
        "units": len(log),
        "upper": np.rint(upper * 10**10).astype("int64").tolist(),
    }
    ROOT.mkdir(exist_ok=True)
    (ROOT / "training.json").write_text(json.dumps(log, indent=1) + "\n")
    (ROOT / "moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(
        len(log),
        sum(len(r["photos"]) for r in log.values()),
        sum(r["triples"] for r in log.values()),
    )


if __name__ == "__main__":
    run()
