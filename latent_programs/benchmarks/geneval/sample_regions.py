"""Generate or verify one complete frozen regional run, logging all programs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import PIL
from generate import SEEDS, SHA, URL, metadata
from PIL import Image

from regions.model import RegionModel

INPUTS = [
    "codec.py",
    "regions/language.py",
    "regions/model.py",
    "regions/palette.py",
    "run/book.npy",
    "run/region_atlas.json",
    "cache/regions/bank.npz",
    "benchmarks/geneval/sample_regions.py",
]


def init():
    global model
    model = RegionModel()


def sample(job):
    index, line, folder, verify = job
    sub = folder / "images" / f"{index:05d}"
    if not verify:
        (sub / "samples").mkdir(parents=True)
        (sub / "metadata.jsonl").write_bytes(line)
    if (sub / "metadata.jsonl").read_bytes() != line:
        raise ValueError(sub)
    logs = []
    for k, seed in enumerate(SEEDS):
        im, program = model.generate(json.loads(line)["prompt"], seed)
        path = sub / "samples" / f"{k:04d}.png"
        if not verify:
            im.save(path, compress_level=1)
        with Image.open(path) as stored:
            if (
                stored.mode != "RGB"
                or stored.size != (1024, 1024)
                or stored.tobytes() != im.tobytes()
            ):
                raise ValueError(path)
        logs.append(
            json.dumps(
                {
                    "id": index,
                    "sample": k,
                    "rgb_sha256": sha256(im.tobytes()).hexdigest(),
                    "program": program,
                },
                separators=(",", ":"),
            )
        )
    return logs


def run(folder, workers, verify):
    folder.mkdir(parents=True, exist_ok=True)
    lines = metadata(folder)
    manifest = {
        "metadata_url": URL,
        "metadata_sha256": SHA,
        "seeds": SEEDS,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "inputs": {
            name: sha256(Path(name).read_bytes()).hexdigest() for name in INPUTS
        },
    }
    path = folder / "manifest.json"
    if not verify:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    if json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Input mismatch")
    jobs = ((index, line, folder, verify) for index, line in enumerate(lines))
    log = folder / "programs.jsonl"
    with (
        ProcessPoolExecutor(workers, initializer=init) as pool,
        log.open("r" if verify else "x") as f,
    ):
        for index, group in enumerate(pool.map(sample, jobs)):
            for record in group:
                if verify:
                    if f.readline() != record + "\n":
                        raise ValueError("Program or pixel hash mismatch")
                else:
                    print(record, file=f)
            if index % 50 == 0:
                print(index + 1, "of", len(lines), flush=True)
        if verify and f.read():
            raise ValueError("Unexpected records")
    print(len(lines) * len(SEEDS), "outputs", sha256(log.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cache/trial1"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.out, args.workers, args.verify)
