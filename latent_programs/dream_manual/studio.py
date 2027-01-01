"""A sketchbook of one-off scenes. No text recognition or planning."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from confluence.code import decode
from tabby.program import compile_scene, edited, signal, visibility

PLATES = ["flutes", "sill", "twilight", "teal", "cafe", "canopy", "silver", "bloom"]
CAPTIONS = [0, 2, 4, 7, 8, 10, 11, 12]

# PDF v3 image objects, width and height in display orientation.
REFERENCES = [
    (1291, 577, 1604),
    (1279, 1024, 1024),
    (1281, 866, 866),
    (1121, 244, 356),
    (1163, 545, 545),
    (1181, 545, 545),
    (1295, 458, 458),
    (1110, 1024, 1024),
]


def save(f, x):
    f.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def store(f, a):
    Image.fromarray(a.round().astype("uint8")).save(f)


def check_move(p, q, change, first, second):
    # Outside the moving group's old and new footprints, a token can change
    # only where a surface explicitly receives its shadow.
    key = next(iter(change)).split("/")[1]
    moving = {key}
    for name, group in p["groups"].items():
        if group.get("parent") in moving:
            moving.add(name)
    affected = [
        i
        for i, s in enumerate(p["surfaces"].values(), 1)
        if s["parent"] in moving or s.get("shadow_from") in moving
    ]
    before, after = visibility(p), visibility(q)
    support = np.isin(before, affected) | np.isin(after, affected)
    changed = np.any(first != second, axis=2)
    outside = changed & ~support.reshape(64, 8, 64, 8).any((1, 3)).repeat(4, 0).repeat(
        4, 1
    )
    assert changed.any() and not outside.any(), (key, changed.sum(), outside.sum())
    return {
        "moving_group": key,
        "descendants": sorted(moving - {key}),
        "pixels_changed": int(changed.sum()),
        "outside_allowed_blocks": int(outside.sum()),
    }


def plate(args):
    i, out, sz, proof = args
    name = PLATES[i - 1]
    directory = out / str(i)
    directory.mkdir(exist_ok=True, parents=True)
    # The authoring module only returns coordinates and a test patch.
    p, patch = import_module("dream_manual." + name).make()
    save(directory / "scene.json", p)
    save(directory / "edit.patch.json", patch)
    p = json.loads((directory / "scene.json").read_text())
    assert len({s["depth"] for s in p["surfaces"].values()}) == len(p["surfaces"])
    if not proof:
        store(directory / "draft.png", signal(p, size=sz))
        return
    tokens = compile_scene(p)
    tf = directory / "tokens.json"
    tf.write_text(json.dumps(tokens, separators=(",", ":")) + "\n")
    decoded = decode(json.loads(tf.read_bytes()))
    store(directory / "decoded.png", decoded)
    q = edited(p, patch)
    changed = decode(compile_scene(q))
    store(directory / "edited.png", changed)
    counts = check_move(p, q, patch, decoded, changed)
    ref, w, h = REFERENCES[i - 1]
    rgb = signal(p, size=sz)
    store(directory / f"field-{sz}.png", rgb)
    frame = rgb if sz == h else signal(p, size=h)
    left = (h - w) // 2
    store(directory / "matched.png", frame[:, left : left + w])
    assert Image.open(directory / "matched.png").size == (w, h)
    fig, prompt = json.loads(Path("dream_sample/prompts.json").read_bytes())[
        CAPTIONS[i - 1]
    ]
    report = dict(
        number=i,
        xref=ref,
        dimensions=[w, h],
        name=name,
        prompt=prompt,
        figure=fig,
        pool_index=CAPTIONS[i - 1],
        groups=len(p["groups"]),
        surfaces=len(p["surfaces"]),
        scene_bytes=(directory / "scene.json").stat().st_size,
        token_sha256=sha256(tf.read_bytes()).hexdigest(),
        **counts,
    )
    save(directory / "record.json", report)
    print(name, report["surfaces"], report["pixels_changed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--size", type=int)
    args = parser.parse_args()
    if any(n not in range(1, 9) for n in args.numbers):
        parser.error("Use scene numbers 1 to 8")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                plate,
                [
                    (
                        n,
                        args.output,
                        args.size or (1024 if args.proof else 384),
                        args.proof,
                    )
                    for n in args.numbers or range(1, 9)
                ],
            )
        )
