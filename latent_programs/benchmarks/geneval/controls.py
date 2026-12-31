"""Separate evaluator sanity checks. Never include these in a benchmark score."""

import json

import numpy as np
from generate import ROOT
from PIL import Image

from objects import render, streams


def make():
    folder = ROOT / "cache" / "control_inputs"
    all_codes = streams()
    examples = [
        ("bird", render(all_codes["Toucan"])),
        ("boat", render(all_codes["Sailboat"])),
        ("bus", render(all_codes["Bus"])),
        ("truck", render(all_codes["Truck"])),
        ("bear", np.load(ROOT / "cache/examples.npz")["original"][1]),
    ]
    for i, (label, pixels) in enumerate(examples):
        path = folder / f"{i:05d}"
        (path / "samples").mkdir(parents=True, exist_ok=True)
        record = {
            "tag": "single_object",
            "prompt": f"a photo of a {label}",
            "include": [{"class": label, "count": 1}],
        }
        (path / "metadata.jsonl").write_text(json.dumps(record) + "\n")
        Image.fromarray(pixels).save(path / "samples/0000.png")


if __name__ == "__main__":
    make()
