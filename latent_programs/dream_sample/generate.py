"""Run the reproducible sample or construct a single supported study scene."""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from confluence.code import decode
from tabby.program import compile_scene, signal

HERE = Path(__file__).resolve().parent


def sample():
    prompts = json.loads((HERE / "prompts.json").read_text())
    ids = random.Random(261212225).sample(range(len(prompts)), 6)
    return [
        {"number": i + 1, "index": k, "figure": prompts[k][0], "prompt": prompts[k][1]}
        for i, k in enumerate(ids)
    ]


def plan(prompt):
    s = prompt.lower()
    if re.search(r"\b(teacup|mug|cup)\b", s):
        word = re.search(
            r"""(?:word|saying|reading)\s+['"“‘]([^’”"']+)""", prompt, re.IGNORECASE
        )
        return {
            "family": "pottery",
            "drink": "tea" if "tea" in s else "coffee",
            "steam": "steam" in s,
            "leaves": "tea leaves" in s,
            "inscription": word[1] if word else "",
        }
    if "portrait" in s or "woman" in s:
        return {
            "family": "portrait",
            "view": "profile" if "profile" in s else "front",
            "glasses": "glasses" in s,
            "braid": "braid" in s,
            "shag": "shag" in s,
            "lamp": "lamp" in s,
        }
    if "lake" in s:
        return {
            "family": "lake",
            "flowers": "flower" in s,
            "ice": "glacial" in s,
            "turquoise": "turquoise" in s,
        }
    if "cat" in s:
        return {
            "family": "window",
            "stripes": "tabby" in s,
            "asleep": bool(re.search("sleep|nap|curled", s)),
            "sun": "sun" in s,
        }
    raise ValueError("No supported subject")


def make(prompt, seed):
    spec = plan(prompt)
    return spec, draw_scene(spec, seed)


def draw_scene(spec, seed):
    """Run the original drawing code with an externally supplied plan."""
    if spec["family"] == "pottery":
        from .pottery import cup as draw
    elif spec["family"] == "portrait":
        from .portrait import portrait as draw
    elif spec["family"] == "lake":
        from .lake import lake as draw
    else:
        from .window import window as draw
    return draw(spec, seed)


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def generate(path, prompt, seed, size):
    spec, scene = make(prompt, seed)
    path.mkdir(parents=True, exist_ok=True)
    save(path / "plan.json", {"prompt": prompt, "seed": seed, "attributes": spec})
    save(path / "scene.json", scene)
    p = json.loads((path / "scene.json").read_text())
    img = signal(p, size=size).round().astype(np.uint8)
    Image.fromarray(img).save(path / f"field-{size}.png")
    if size >= 768:
        z = compile_scene(p)
        (path / "tokens.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
        Image.fromarray(decode(z)).save(path / "decoded.png")
    print(path, len(p["groups"]), len(p["surfaces"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--prompt")
    cli.add_argument("--seed", type=int, default=2024)
    cli.add_argument("--pick", nargs="+", type=int)
    cli.add_argument("--size", type=int, default=1024)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prompt:
        generate(args.out, args.prompt, args.seed, args.size)
    else:
        rows = sample()
        save(args.out / "selected.json", rows)
        for entry in rows:
            if not args.pick or entry["number"] in args.pick:
                generate(
                    args.out / str(entry["number"]),
                    entry["prompt"],
                    args.seed,
                    args.size,
                )
