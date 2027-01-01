"""Fit threshold rules to manually estimated water bands. No COCO labels are used."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image
from .measure_sky import learn
from .ripple_shape import HERE, features


def target(mark):
    if mark == "-":
        return np.zeros((10, 1), bool)
    a, b = [int(x, 16) for x in mark]
    if not 0 <= a < b <= 10:
        raise ValueError("Expected an upper and lower edge in tenths")
    rows = np.arange(10)[:, None]
    return (a <= rows) & (rows < b)


def examples():
    for uid, mark in json.loads((HERE / "ripple_fit.json").read_bytes()).items():
        gray = cv.cvtColor(image(int(uid), False), cv.COLOR_RGB2GRAY)
        yield int(uid), features(gray), target(mark)


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(learn(list(examples()), steps=80), indent=1) + "\n"
    )
