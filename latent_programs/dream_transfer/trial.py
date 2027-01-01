"""Run the complementary eight once, storing every parse error alongside the renders."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from confluence.code import decode
from dream_sample.generate import draw_scene, make, sample, save
from tabby.program import compile_scene, signal

HERE = Path(__file__).resolve().parent
LP = HERE.parent
POOL = LP / "dream_sample/prompts.json"


def snapshot(model):
    paths = [
        *HERE.glob("*.py"),
        *HERE.glob("*.mjs"),
        *(LP / "dream_sample").glob("*.py"),
        *(LP.parent / "docs/generator").rglob("*.mjs"),
        *(LP / "tabby").glob("*.py"),
        LP / "codec.py",
        LP / "sill/program.py",
        LP / "run/book.npy",
        LP / "confluence/code.py",
        LP / "promptcraft/fit.py",
        HERE / "PROTOCOL.md",
    ]
    digests = {
        str(p.relative_to(LP.parent)): sha256(p.read_bytes()).hexdigest() for p in paths
    }
    digests.update(
        {
            "fit/" + p.name: sha256(p.read_bytes()).hexdigest()
            for p in model.glob("*.json")
        }
    )
    return dict(sorted(digests.items()))


def render(task):
    folder, full = task
    p = json.loads((folder / "scene.json").read_bytes())
    z = compile_scene(p)
    decoded = decode(z)
    (folder / "tokens.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decoded).save(folder / "decoded.png")
    if full:
        rgb = signal(p, size=1024).round().astype(np.uint8)
        Image.fromarray(rgb).save(folder / "field-1024.png")
    print("Rendered", folder, flush=True)


def verify(plan, scene):
    expected = draw_scene(plan["resolved"], plan["seed"])
    assert expected["groups"] == scene["groups"]
    assert expected["surfaces"].keys() == scene["surfaces"].keys()
    allowed = {edit["group"] for edit in plan["edits"]}
    changed = 0
    for name, surface in expected["surfaces"].items():
        actual = scene["surfaces"][name]
        if (
            surface["parent"] in allowed
            and surface["tone"]["base"] != actual["tone"]["base"]
        ):
            surface["tone"]["base"] = actual["tone"]["base"]
            changed += 1
    assert expected == scene
    return changed


def run(model, out):
    frozen = snapshot(model)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "frozen.json", frozen)
    print(
        "Planner snapshot",
        sha256((out / "frozen.json").read_bytes()).hexdigest(),
        flush=True,
    )
    training = json.loads((model / "training.json").read_bytes())
    assert training == sample()
    seen = {r["index"] for r in training}
    pool = json.loads(POOL.read_bytes())
    rows = [
        {"index": i, "figure": fig, "prompt": text}
        for i, (fig, text) in enumerate(pool)
        if i not in seen
    ]
    assert len(rows) == 8 and len({text for fig, text in pool}) == 14
    predictions = json.loads(
        subprocess.check_output(
            ["node", str(HERE / "predict.mjs"), str(model)],
            input=json.dumps([r["prompt"] for r in rows]).encode(),
        )
    )
    jobs = []
    for i, (row, variants) in enumerate(zip(rows, predictions, strict=True), 1):
        row["number"] = i
        prompt = row["prompt"]
        try:
            attrs, scene = make(prompt, 2024)
            variants["previous"] = {
                "plan": {"prompt": prompt, "seed": 2024, "attributes": attrs},
                "scene": scene,
            }
        except ValueError as error:
            variants["previous"] = {"error": str(error)}
        row["results"] = {}
        recorded = {}
        for label in ("transfer", "frozen", "browser", "previous"):
            case = variants[label]
            if "error" in case:
                row["results"][label] = case
                continue
            spec, p = case["plan"], case["scene"]
            assert spec["prompt"] == prompt
            if spec.get("source") == "examples":
                changes = verify(spec, p)
                origin = "examples"
            else:
                changes = 0
                origin = "previous" if label == "previous" else "browser"
            digest = sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
            folder = out / str(i) / label
            folder.mkdir(parents=True)
            save(folder / "plan.json", spec)
            if digest not in recorded:
                recorded[digest] = label
                save(folder / "scene.json", p)
                jobs.append((folder, label == "transfer"))
            row["results"][label] = {
                "source": origin,
                "example": spec.get("example"),
                "edits": spec.get("edits", []),
                "base_tones_changed": changes,
                "scene_folder": recorded[digest],
                "scene_sha256": digest,
            }
        print(i, row["results"]["transfer"], flush=True)
    save(out / "results.json", rows)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(render, jobs))
    assert snapshot(model) == frozen


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.model, args.out)
