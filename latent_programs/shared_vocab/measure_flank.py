"""Rebuild bilateral contour votes from the original peak judgments."""

import argparse
import json
from pathlib import Path

import cv2

from .flank_shape import features
from .measure_outline import examples, train

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    record = train(examples(features))
    args.output.write_text(json.dumps(record, separators=(",", ":")) + "\n")
