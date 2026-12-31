"""Verify rendered pixels and annotation choices using the public scene log."""

import hashlib
import json
from pathlib import Path

from clarity.confirm import requests
from clarity.controls import Control, modify
from clarity.draw import ROOT, scenes
from clarity.framed import Framed
from clarity.model import Isolated
from regions.model import RegionModel


def replay():
    original = RegionModel()
    models = {"original": Isolated(original=True), "isolated": Isolated()}
    tests = list(scenes(original.classes))
    count = 0
    folder = ROOT / "draws"
    folder.mkdir(exist_ok=True, parents=True)
    for line in Path("run/clarity_scenes.jsonl").read_text().splitlines():
        record = json.loads(line)
        group, text, seed, _ = tests[record["id"]]
        assert (group, text, seed) == (record["group"], record["text"], record["seed"])
        model = models[record["program"]["atlas"]]
        model.surface = record["variant"].endswith("_surface")
        program = model.compile(text, seed)
        program["resolution"] = 640
        if program != record["program"]:
            raise ValueError(f"program mismatch at {record['path']}")
        image = model.render(program)
        if hashlib.sha256(image.tobytes()).hexdigest() != record["rgb_sha256"]:
            raise ValueError(f"pixel mismatch at {record['path']}")
        if record["variant"] == "original":
            p = original.compile(text, seed)
            p["resolution"] = 640
            assert image.tobytes() == original.render(p).tobytes()
        image.save(folder / Path(record["path"]).name, compress_level=1)
        count += 1
    assert count == 800
    print(
        "Verified",
        count,
        "programs and images, including 320 base renderer comparisons.",
    )

    control = Control(original=True)
    fresh = Framed()
    fresh_tests = list(requests(original.classes))
    for category in ["controls", "fresh"]:
        for line in Path("run/clarity_" + category + ".jsonl").read_text().splitlines():
            r = json.loads(line)
            group, text, seed, *_ = (fresh_tests if category == "fresh" else tests)[
                r["id"]
            ]
            assert (group, text, seed) == (r["group"], r["text"], r["seed"])
            model = fresh if r["variant"] == "framed" else control
            program = model.compile(text, seed)
            program["resolution"] = 640
            if category == "controls":
                program = modify(program, r["variant"])
            assert program == r["program"]
            image = model.render(program)
            assert hashlib.sha256(image.tobytes()).hexdigest() == r["rgb_sha256"]
            image.save(folder / Path(r["path"]).name, compress_level=1)
            count += 1
    assert count == 1600
    print(
        "Verified",
        count,
        "programs and images, including 320 comparisons with RegionModel.",
    )


if __name__ == "__main__":
    replay()
