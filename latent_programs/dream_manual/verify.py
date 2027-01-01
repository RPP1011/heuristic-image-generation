"""Verify the saved programs by reauthoring, compiling and decoding independently."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from confluence.code import decode
from tabby.program import compile_scene, edited

from .studio import PLATES, check_move


def check(d):
    p = json.loads((d / "scene.json").read_bytes())
    r = json.loads((d / "record.json").read_bytes())
    assert list(Image.open(d / "matched.png").size) == r["dimensions"]
    if "name" in r:
        original, change = import_module(
            "dream_manual." + PLATES[r["number"] - 1]
        ).make()
        assert json.loads(json.dumps(original)) == p
        assert change == json.loads((d / "edit.patch.json").read_bytes())
        assert r["scene_bytes"] == (d / "scene.json").stat().st_size
    z = json.loads((d / "tokens.json").read_bytes())
    assert compile_scene(p) == z
    rgb = decode(z)
    np.testing.assert_array_equal(np.asarray(Image.open(d / "decoded.png")), rgb)
    if "name" in r:
        q = edited(p, change)
        rgb2 = decode(compile_scene(q))
        np.testing.assert_array_equal(np.asarray(Image.open(d / "edited.png")), rgb2)
        record = check_move(p, q, change, rgb, rgb2)
        assert all(r[k] == v for k, v in record.items())
    return r["pool_index"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dst = parser.parse_args().output
    with ProcessPoolExecutor(max_workers=3) as workers:
        checked = list(
            workers.map(
                check,
                [dst / str(n) for n in range(1, 9)]
                + [dst / "previous" / str(n) for n in range(1, 7)],
            )
        )
        assert sorted(checked) == list(range(14))
    print("All 14 scenes and token grids reproduced. Eight edit tests passed.")
