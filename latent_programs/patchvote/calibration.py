"""Measure the same rank score on real gestures and single-subject renders."""

from zipfile import ZipFile

import cv2
import numpy as np

from claims.data import PANELS
from discovery.hidden import interval
from discovery.review import tasks

from . import means, vote
from .data import ROOT
from .features import WORDS, describe
from .readout import ranks
from .render import MODELS, NAMES
from .score import write


def rendered():
    suite = tasks()
    with np.load(ROOT / "decoded.npz") as f:
        locations = {
            k: p
            for k, p in zip(f["keys"], f["centers"], strict=True)
            if suite[k][0] != "pair"
        }
    assert len(locations) == 320
    words = [suite[k][1][0] for k in locations]
    output = []
    for j, model in enumerate(MODELS):
        features = []
        with ZipFile(model.ROOT / "images.zip") as arc:
            for key, p in locations.items():
                rgb = cv2.imdecode(
                    np.frombuffer(arc.read(key + ".png"), np.uint8), cv2.IMREAD_COLOR
                )[:, :, ::-1].copy()
                features.append(describe(rgb, (p[j] + 0.5) / 32))
        output.append(
            {
                k: np.stack(values)
                for k, values in zip(
                    vote.BLOCKS, zip(*features, strict=True), strict=True
                )
            }
            | {"words": np.array(words)}
        )
    return output


def summarize(groups):
    values = np.stack([np.array(v) for _, v in sorted(groups.items())])
    return {
        "words": len(groups),
        "methods": ["photos", *NAMES],
        "metrics": ["relative_rank", "top1", "top5"],
        "means": interval(values),
        "generated_minus_photos": interval(values[:, 1:] - values[:, [0]]),
    }


def run():
    cv2.setNumThreads(1)
    generated = rendered()
    panels = {k: vote.load(k) for k in PANELS}
    result = {}
    for name, test in panels.items():
        train = {
            k: np.concatenate([p[k] for s, p in panels.items() if s != name])
            for k in ["words", "ids", *vote.BLOCKS]
        }
        assert not set(train["ids"]) & set(test["ids"])
        assert set(train["words"]) == set(WORDS)
        data = means.summarize(train)
        inputs = [test, *generated]
        scores = [means.score(data, f) for f in inputs]
        rows = {}
        for j, w in enumerate(WORDS):
            if w not in test["words"]:
                continue
            rows[w] = [
                ranks(s[f["words"] == w], j).mean(0).tolist()
                for s, f in zip(scores, inputs, strict=True)
            ]
        r = summarize(rows)
        result[name] = {**r, "rows": rows, "missing": sorted(set(WORDS) - set(rows))}
        print(name, r["words"], np.round(np.array(r["means"])[:, :, 0] * 100, 2))
        print(
            "memory - photo",
            np.round(np.array(r["generated_minus_photos"])[-1] * 100, 2),
        )
    write("calibration", result)


if __name__ == "__main__":
    run()
