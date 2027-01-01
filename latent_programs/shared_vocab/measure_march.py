"""Fit the standing-figure tests on manually judged full silhouette candidates."""

import argparse
import json
from pathlib import Path

import cv2 as cv

from .generalize_study import image, splits
from .march_shape import HERE, measurements
from .measure_outline import train
from .pedestrian_shape import weights
from .traffic_votes import scan


def examples():
    groups, small = splits()
    pool = set(groups["development"] + groups["reserved"]) - set(small)
    samples = json.loads((HERE / "march_marks.json").read_bytes())
    proposals = {}
    for uid, x, y, h, sign in samples:
        if uid not in pool or sign not in (-1, 1):
            raise ValueError("Invalid training mark")
        if uid not in proposals:
            gray = cv.cvtColor(image(uid, False), cv.COLOR_RGB2GRAY)
            peaks = scan(
                gray, {"person": weights()}, limit=15, minimum=4.35, patch=False
            )["person"]
            proposals[uid] = (gray, {r[1:4]: r for r in peaks})
        gray, peaks = proposals[uid]
        proposal = peaks[x, y, h]
        yield measurements(gray, proposal)[0], sign


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    out = cli.parse_args().output
    out.write_text(json.dumps(train(examples()), separators=(",", ":")))
