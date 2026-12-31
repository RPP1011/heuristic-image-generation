"""Pin upstream inputs and generate all images for the official GenEval 2 judge."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from regions.model import RegionModel

REV = "a6e82d2289e8d418f27f0adee77908b07060eea3"
FILES = {
    "geneval2_data.jsonl": "09233adbc9f877fba205f1a20efa4a8640e7e62a91dfd55893562bed8a928e43",
    "evaluation.py": "90791e35321a1a2bf65366517dd60f39037f90435490eb122c0027b52d42cda9",
}
ROOT = Path("cache/geneval2")
FROZEN = Path("benchmarks/geneval/regions01/manifest.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get_data():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = ROOT / name
        if not dest.exists():
            with urlopen(
                f"https://raw.githubusercontent.com/facebookresearch/GenEval2/{REV}/{name}",
                timeout=60,
            ) as response:
                data = response.read()
            if digest(data) != expected:
                raise ValueError(name)
            dest.write_bytes(data)
        if digest(dest.read_bytes()) != expected:
            raise ValueError(name)
    return list(
        map(json.loads, (ROOT / "geneval2_data.jsonl").read_text().splitlines())
    )


def run(verify=False):
    for name, sha in json.loads(FROZEN.read_text())["inputs"].items():
        if digest(Path(name).read_bytes()) != sha:
            raise ValueError(name)
    prompts = [r["prompt"] for r in get_data()]
    if len(prompts) != 800 or len(set(prompts)) != 800:
        raise ValueError("GenEval 2 prompt coverage")
    model = RegionModel()
    paths = {}
    records = []
    if not verify:
        (ROOT / "images").mkdir()
    for i, text in enumerate(prompts):
        image, program = model.generate(text, seed=42)
        path = ROOT / "images" / f"{i:04d}.png"
        if not verify:
            image.save(path, compress_level=1)
        with Image.open(path) as im:
            if (
                im.mode != "RGB"
                or im.size != (1024, 1024)
                or im.tobytes() != image.tobytes()
            ):
                raise ValueError(path)
        paths[text] = str(path)
        records.append(
            {"id": i, "program": program, "rgb_sha256": digest(image.tobytes())}
        )
    outputs = {
        "image_paths.json": json.dumps(paths, indent=2) + "\n",
        "programs.jsonl": "".join(
            json.dumps(r, separators=(",", ":")) + "\n" for r in records
        ),
    }
    for name, value in outputs.items():
        path = ROOT / name
        if not verify:
            path.write_text(value)
        if path.read_text() != value:
            raise ValueError(path)
        print(name, digest(value.encode()))
    print(
        len(records),
        "images,",
        sum(not r["program"]["layers"] for r in records),
        "empty programs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
