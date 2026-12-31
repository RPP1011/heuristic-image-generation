"""Prepare ELLA DPG-Bench grids. Only the official prompt files reach generation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

REV = "3c228f1dc6c4d3cad0a47493816151a419f14db3"
UPSTREAM = f"https://codeload.github.com/TencentQQGYLab/ELLA/zip/{REV}"
PROMPTS_SHA = "f67937778331f97e858227717ca1b215ffce1804d6ee12a5bdcef516433939c3"
SOURCES = {
    "README.md": "34ae58fe34287bb22ccfc1a6d612ffbb318508c94458ab40be7692cbe136635c",
    "dpg_bench/dpg_bench.csv": "68f507652a49aaa4f103f17bbf25e2322a9a318dc61380e6534b749fbf9317aa",
    "dpg_bench/compute_dpg_bench.py": "0b2aa9977974e6df26efe93eef056f39aa9e1e3a517126ed329745e7ff37e03d",
    "dpg_bench/dist_eval.sh": "0f239546cf2ef439b3f224d5963ea60f38268be0c495456ca5f235636e2c91bc",
}
ROOT = Path("cache/dpg")
FROZEN = Path("benchmarks/geneval/regions01/manifest.json")
FROZEN_SHA = "f4fe4323660169e0222955fe3f2c5efdb7fb1eb5ca4e6ed6e07d21f93c5e85e7"
SEEDS = (42, 43, 44, 45)
SIDE = 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_sources(prompts, sources):
    content = json.dumps(
        prompts, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    if len(prompts) != 1065 or digest(content) != PROMPTS_SHA:
        raise ValueError("Unexpected ELLA prompt set")
    for name, expected in SOURCES.items():
        if digest(sources[name]) != expected:
            raise ValueError(name)
    return content


def download():
    """Read selected archive members only. Pin content, independent of ZIP packaging."""
    with (
        urlopen(UPSTREAM, timeout=90) as response,
        ZipFile(io.BytesIO(response.read())) as z,
    ):
        root = f"ELLA-{REV}/"
        prefix = root + "dpg_bench/prompts/"
        prompts = {
            name[len(prefix) : -4]: z.read(name).decode("utf-8")
            for name in z.namelist()
            if name.startswith(prefix) and name.endswith(".txt")
        }
        sources = {name: z.read(root + name) for name in SOURCES}
    data = verify_sources(prompts, sources)
    for name, body in {**sources, "prompts.json": data}.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def inputs():
    if not (ROOT / "prompts.json").exists():
        download()
    prompts = json.loads((ROOT / "prompts.json").read_bytes())
    verify_sources(prompts, {name: (ROOT / name).read_bytes() for name in SOURCES})
    return prompts


def verify_model():
    data = FROZEN.read_bytes()
    if digest(data) != FROZEN_SHA:
        raise ValueError("Changed region model manifest")
    for name, sha in json.loads(data)["inputs"].items():
        if digest(Path(name).read_bytes()) != sha:
            raise ValueError(name)


def grid(model, prompt, side=SIDE):
    image = Image.new("RGB", (2 * side, 2 * side))
    records = []
    for i, seed in enumerate(SEEDS):
        tile, program = model.generate(prompt, seed=seed)
        if tile.mode != "RGB" or tile.size != (side, side):
            raise ValueError("Unexpected native output")
        image.paste(tile, (i % 2 * side, i // 2 * side))
        records.append(
            {"seed": seed, "program": program, "rgb_sha256": digest(tile.tobytes())}
        )
    return image, records


def run(prompts, verify):
    from regions.model import RegionModel

    verify_model()
    model = RegionModel()
    folder = ROOT / "images"
    if not verify:
        folder.mkdir()
    log = ROOT / "programs.jsonl"
    manifest = {
        "revision": REV,
        "seeds": list(SEEDS),
        "side": SIDE,
        "prompts_sha256": PROMPTS_SHA,
        "model_manifest_sha256": FROZEN_SHA,
        "rows": len(prompts),
    }
    import numpy as np
    import PIL

    manifest.update(numpy=np.__version__, pillow=PIL.__version__)
    with log.open("r" if verify else "x", encoding="utf-8") as fp:
        for item, prompt in sorted(prompts.items()):
            image, tiles = grid(model, prompt)
            path = folder / f"{item}.png"
            if not verify:
                image.save(path, compress_level=1)
            with Image.open(path) as saved:
                if (
                    saved.format != "PNG"
                    or saved.mode != "RGB"
                    or saved.size != image.size
                    or saved.tobytes() != image.tobytes()
                ):
                    raise ValueError(path)
            row = (
                json.dumps(
                    {"id": item, "tiles": tiles, "rgb_sha256": digest(image.tobytes())},
                    separators=(",", ":"),
                )
                + "\n"
            )
            if verify:
                if fp.readline() != row:
                    raise ValueError(f"Program mismatch: {item}")
            else:
                fp.write(row)
        if verify and fp.read():
            raise ValueError("Extra programs")
    if set(folder.iterdir()) != {folder / f"{k}.png" for k in prompts}:
        raise ValueError("Extra files in image tree")
    manifest["log_sha256"] = digest(log.read_bytes())
    path = ROOT / "manifest.json"
    if not verify:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    if json.loads(path.read_bytes()) != manifest:
        raise ValueError("Manifest mismatch")
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--generate", action="store_true", help="Generate into a fresh output folder"
    )
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Replay frozen generation and compare all RGB bytes",
    )
    args = parser.parse_args()
    prompts = inputs()
    print(len(prompts), "pinned prompts")
    if args.generate or args.verify:
        run(prompts, args.verify)
