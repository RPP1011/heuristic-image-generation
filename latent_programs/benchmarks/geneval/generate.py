"""Generate frozen 128px samples in the official GenEval folder structure. No judge."""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from program import Model

REV = "af4902f24d3ca90ebbb446dd9891a59e0f82725f"
URL = f"https://raw.githubusercontent.com/djghosh13/geneval/{REV}/prompts/evaluation_metadata.jsonl"
SHA = "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13"
SEEDS = (42, 43, 44, 45)
DEFAULT = ROOT / "cache/geneval"


def metadata(folder):
    source = folder / "evaluation_metadata.jsonl"
    if source.exists():
        data = source.read_bytes()
    else:
        with urlopen(URL, timeout=45) as f:
            data = f.read()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("GenEval metadata checksum mismatch")
    if not source.exists():
        source.write_bytes(data)
    return data.splitlines(keepends=True)


def run(folder, verify=False):
    folder.mkdir(parents=True, exist_ok=True)
    lines = metadata(folder)
    model = Model()
    counts = Counter()
    combined = sha256()
    directory = folder / "images"
    if directory.exists() and not verify:
        raise FileExistsError(
            f"{directory} already exists. Use --verify or choose a new --out."
        )
    for index, line in enumerate(lines):
        item = json.loads(line)
        sub = directory / f"{index:05d}"
        path = sub / "metadata.jsonl"
        if not verify:
            (sub / "samples").mkdir(parents=True)
            path.write_bytes(line)
        if path.read_bytes() != line:
            raise ValueError(str(path))
        images = [sub / "samples" / f"{i:04d}.png" for i in range(len(SEEDS))]
        for seed, file in zip(SEEDS, images, strict=True):
            code, _ = model.generate(item["prompt"], seed=seed)
            pixels = model.decode(code)
            if not verify:
                Image.fromarray(pixels).save(file)
            with Image.open(file) as im:
                if (
                    im.mode != "RGB"
                    or im.size != (128, 128)
                    or im.format != "PNG"
                    or im.tobytes() != pixels.tobytes()
                ):
                    raise ValueError(f"Invalid RGB output or replay mismatch at {file}")
            counts[item["tag"]] += 1
            combined.update(pixels.tobytes())
        if set((sub / "samples").iterdir()) != set(images):
            raise ValueError(f"Unexpected samples at {sub}")
    if set(directory.iterdir()) != {directory / f"{i:05d}" for i in range(len(lines))}:
        raise ValueError("Prompt set mismatch")
    manifest = {
        "metadata_url": URL,
        "metadata_sha256": SHA,
        "seeds": list(SEEDS),
        "prompts": len(lines),
        "images": sum(counts.values()),
        "by_task": counts,
        "sha256_rgb": combined.hexdigest(),
        "files": {
            f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ["program.py", "codec.py", "run/book.npy", "run/grammar.npz"]
        },
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "judge": "not run by this script",
    }
    if not verify:
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Regenerate in memory and compare all decoded RGB values.",
    )
    args = parser.parse_args()
    run(args.out, args.verify)
