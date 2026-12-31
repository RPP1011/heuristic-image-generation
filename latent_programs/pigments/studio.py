"""Build an offline material and mesh inspector from real scene programs."""

import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from contrastive.shape import controls
from distinctive.generate import plan as prior
from elastic.editor import attach
from elastic.mesh import bend, lattice
from gestures.inspect import export
from quality.inspect import compact

from .data import CACHE, ROOT, WORDS
from .generate import paint, plan, strip, swatches


def bent(prompt, seed, subject, mix):
    stripped, _ = strip(prompt)
    z = plan(prompt, seed)
    if not 1 <= subject < len(z["groups"]):
        raise ValueError("Choose a subject from the prompt, starting at one")
    _, _, sites, nodes, _ = list(controls(stripped, seed, 0))[subject - 1]
    bend(z["groups"][subject], sites, lattice(nodes, mix))
    return z


def materials(group, noun):
    def pack(parts):
        return b64encode(
            np.array([p["rgb"] for p in parts], dtype="uint8").tobytes()
        ).decode()

    tones = {"original": [None, None, pack(group["parts"]), None]}
    for word in WORDS:
        d = swatches()[noun][word]
        colors = []
        for whole in (False, True):
            if d["rgb"] is None:
                colors.append(None)
            else:
                sample = {
                    "parts": [p.copy() for p in group["parts"]],
                    "regions": group["regions"],
                }
                paint(sample, d["rgb"], whole=whole)
                colors.append(pack(sample["parts"]))
        tones[word] = [d["rgb"], d["count"], *colors]
    return tones


def encode(item):
    cv2.setNumThreads(1)
    key, (prompt, seed) = item
    bare, pairs = strip(prompt)
    base = prior(bare, seed)
    original = plan(prompt, seed)
    sources = list(controls(bare, seed, 0))
    z = deepcopy(original)
    for i, (noun, modifier) in enumerate(pairs, 1):
        w, k, _, nodes, center = sources[i - 1]
        assert w == noun
        g = z["groups"][i]
        colors = materials(base["groups"][i], noun)
        g["material"] = [noun, k, modifier, colors]
        g["motion"] = [*center.tolist(), nodes.tolist(), [1 / 3] * 3]
    return compact((key, ("custom", prompt.split(), seed)), planner=lambda *_: z)


def build(items, folder=CACHE, *, workers=1):
    items = list(items)
    if not items or any(not 0 <= seed < 2**32 for _, (_, seed) in items):
        raise ValueError("Supply at least one prompt and an unsigned 32-bit seed")
    if workers == 1:
        rows = list(map(encode, items))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = []
            for k, row in enumerate(pool.map(encode, items, chunksize=2), 1):
                rows.append(row)
                if k % 80 == 0:
                    print("editor", k, flush=True)
    export(plan, folder, rows=rows)
    p = folder / "scenes.html"
    p.write_text(
        p.read_text().replace(
            "Explore shape and light", "Move a region and compare materials"
        )
    )
    attach(p, manual=[])
    page = p.read_text()
    controls_html = Path(__file__).with_name("controls.html").read_text()
    script = Path(__file__).with_name("paint.js").read_text()
    for a, b in [
        ("Bend a shape and compare materials", "Shape and color"),
        (
            "All 520 frozen scenes in the new study.",
            f"{len(items)} programs from prompts and seeds.",
        ),
        ("Frozen prompt and seed", "Prompt and seed"),
        (
            "base:'Original vocabulary'",
            "custom:'Text prompt',base:'Original vocabulary'",
        ),
        ("<h2>Apply changes to</h2>", controls_html + "<h2>Apply changes to</h2>"),
        ("const list=$('trial');", script + "\nconst list=$('trial');"),
        (
            "expandBends(scene, motions[index]);",
            "loadPalette(scene);\n    expandBends(scene,scene.groups.slice(1).map(g=>g.motion));",
        ),
        ("function draw(){", "function draw(){\n refreshPalette();"),
        ('id="outline" checked', 'id="outline"'),
        ("<title>Scene study", "<title>Shape and color"),
    ]:
        assert page.count(a) == 1, a
        page = page.replace(a, b)
    if len(rows) == 1:
        for name in ["prev", "next"]:
            page = page.replace(f'<button id="{name}"', f'<button hidden id="{name}"')
    p.write_text(page)
    return p


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        if args.all:
            cases = json.loads((ROOT / "suite.json").read_text())
            items = [(k, (text, seed)) for k, (text, seed, _) in cases.items()]
        else:
            items = [
                (f"scene {i}", (p, args.seed)) for i, p in enumerate(args.prompts, 1)
            ]
        print(build(items, args.out, workers=2 if args.all else 1).resolve())
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
