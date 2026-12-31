"""Replay logged programs, check RGB bytes and build local review thumbnails."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from regions.model import RegionModel


def init():
    global model
    model = RegionModel()


def replay(row):
    frame = model.render(row["program"])
    if hashlib.sha256(frame.tobytes()).hexdigest() != row["rgb_sha256"]:
        raise ValueError(f"RGB mismatch at {row['id']}/{row['sample']}")
    dest = Path("cache/thumbs") / f"{row['id']}-{row['sample']}.jpg"
    frame.resize((256, 256)).save(dest, quality=86)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for name, digest in json.loads((args.folder / "manifest.json").read_text())[
        "inputs"
    ].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input mismatch for {name}")
    rows = list(
        map(json.loads, (args.folder / "programs.jsonl").read_text().splitlines())
    )
    Path("cache/thumbs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, initializer=init) as pool:
        print(len(list(pool.map(replay, rows, chunksize=4))), "verified")
