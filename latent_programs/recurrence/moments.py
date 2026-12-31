"""Measure within-photo variation and the contrast of each spoken observation."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from contours.support import preview
from quality.data import CACHE as PHOTOS
from quality.data import targets
from referents.data import CACHE as SOURCE
from referents.data import OUT as OLD
from referents.speech import cues

from .data import ROOT
from .features import DIM, contrast, features

Q = 65536


def one(item):
    cv2.setNumThreads(1)
    uid, allowed = item
    record = orjson.loads((SOURCE / "speech" / (uid + ".json")).read_bytes())
    rgb = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    x = features(rgb)
    flat = x.reshape(-1, DIM).astype("d")
    cov = (flat.T @ flat) / len(flat)
    rows = []
    for e, _ in cues(record, set(allowed)):
        name = e[0]
        mass = float(np.clip(allowed[name], 0.25, 1.10))
        d = contrast(x, e, rgb.shape[:2])
        rows.append((name, np.rint(Q * mass * np.r_[1, d]).astype("int64")))
    assert sorted(name for name, _ in rows) == sorted(allowed)
    return uid, cov, rows


def collect(phase):
    ROOT.mkdir(exist_ok=True)
    mentions = json.loads((OLD / (phase + "-mentions.json")).read_text())
    allowed = defaultdict(dict)
    for name, entries in mentions.items():
        for uid, (_, weight) in entries.items():
            allowed[uid][name] = weight
    split = targets()
    if phase == "fit":
        assert set(allowed) <= set(split["train"]) and set(mentions) == set(
            split["words"]
        )
    else:
        assert {k: set(d) for k, d in mentions.items()} == {
            k: set(v) for k, v in split["lessons"].items()
        }
        assert all(len(v) == 8 for v in mentions.values())
    cov = np.zeros((DIM, DIM))
    totals = {k: np.zeros(DIM + 1, dtype="int64") for k in sorted(mentions)}
    events = 0
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, (uid, c, rows) in enumerate(
            pool.map(one, sorted(allowed.items()), chunksize=8)
        ):
            cov += c
            for w, summary in rows:
                totals[w] += summary
                events += 1
            if (i + 1) % 500 == 0:
                print(phase, i + 1, events, flush=True)
    assert events == sum(map(len, mentions.values()))
    print(phase, len(allowed), events, flush=True)
    (ROOT / (phase + ".json")).write_text(
        json.dumps({k: v.tolist() for k, v in totals.items()}, separators=(",", ":"))
        + "\n"
    )
    if phase == "fit":
        center = sum(totals.values())
        packet = {
            "photos": len(allowed),
            "dim": DIM,
            "events": events,
            "mean": np.rint(Q * center[1:] / center[0]).astype(int).tolist(),
            "cov": np.rint((cov / len(allowed))[np.triu_indices(DIM)] * 2**24)
            .astype(int)
            .tolist(),
        }
        (ROOT / "moments.json").write_text(
            json.dumps(packet, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    collect("fit")
    collect("lessons")
