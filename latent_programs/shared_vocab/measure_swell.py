"""Fit threshold rules to manually estimated water bands. No COCO labels are used."""

import argparse
import json
from pathlib import Path

import cv2 as cv

from .generalize_study import image
from .measure_ripple import target
from .measure_sky import learn
from .swell_shape import HERE, features


def examples():
    marks = json.loads((HERE / "ripple_fit.json").read_bytes())
    extra = json.loads((HERE / "swell_marks.json").read_bytes())
    if marks.keys() & extra.keys():
        raise ValueError("Duplicate water marks")
    frames = {
        int(i): cv.cvtColor(image(int(i), False), cv.COLOR_RGB2GRAY)
        for i in marks | extra
    }
    for sigma in (0, 0.54, 0.94):
        for uid, mark in (marks | extra).items():
            gray = frames[int(uid)]
            if sigma:
                gray = cv.GaussianBlur(gray, (5, 5), sigma)
            yield int(uid), features(gray), target(mark)


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(learn(list(examples()), steps=200), indent=1) + "\n"
    )
