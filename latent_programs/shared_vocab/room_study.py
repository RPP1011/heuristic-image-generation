"""Recover the fixed sample for the saved panel edit comparison."""

import json
import random

from .catalog import ROOT

INDOOR = {
    "chair",
    "bed",
    "couch",
    "dining_table",
    "oven",
    "microwave",
    "refrigerator",
    "sink",
    "toilet",
    "tv",
}


def sample():
    records = json.loads((ROOT / "run/shared_vocab/photos.json").read_bytes())
    indoor = [x["uid"] for x in records if INDOOR.intersection(x["labels"])]
    rest = [x["uid"] for x in records if x["uid"] not in indoor]
    r = random.Random(601)
    return r.sample(indoor, 18), r.sample(rest, 18)
