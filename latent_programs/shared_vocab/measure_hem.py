"""Fit short-range body continuation from development photographs with rulers."""

import argparse
import json
from pathlib import Path

import cv2 as cv

from .generalize_study import image, splits
from .hem_shape import HERE, levels, measurements
from .measure_sky import learn


def examples():
    groups, small = splits()
    fit = set(groups["development"] + groups["reserved"]) - set(small)
    for i, x, y, d, extent in json.loads((HERE / "hem_marks.json").read_bytes()):
        if i not in fit or not 0 <= extent <= 8:
            raise ValueError("Unexpected extent mark")
        if not extent:
            continue
        g = cv.cvtColor(image(i, False), cv.COLOR_RGB2GRAY)
        yield i, measurements(g, x, y, d), (levels <= extent)[:, None]


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(learn(list(examples()), steps=120), indent=1) + "\n"
    )
