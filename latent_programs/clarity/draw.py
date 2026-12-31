"""Balanced development scenes, independent of any benchmark.

Each class occurs once per role and group. The generator gets text and seed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from clarity.model import Isolated

ROOT = Path("cache/clarity")
COLORS = (
    "navy",
    "gold",
    "teal",
    "purple",
    "red",
    "green",
    "coral",
    "pink",
    "yellow",
    "blue",
)


def scenes(labels):
    labels = sorted(labels)
    rng = np.random.default_rng(7731)
    for category in ["single", "repeat", "mixed", "tinted"]:
        order = rng.permutation(len(labels))
        for i, idx in enumerate(order):
            noun = labels[idx]
            other = labels[order[(i + 1) % len(labels)]]
            if category == "single":
                words = noun
                names = [noun]
            elif category == "repeat":
                words = f"3 {noun}"
                names = [noun] * 3
            elif category == "mixed":
                words = f"{noun} and {other}"
                names = [noun, other]
            else:
                colors = rng.choice(COLORS, 2, replace=False)
                words = f"{colors[0]} {noun} and {colors[1]} {other}"
                names = [noun, other]
            yield (
                category,
                "studio display of " + words,
                int(rng.integers(10000, 2**31)),
                names,
            )


def targets(program, model):
    result = []
    for layer in program["layers"]:
        pos = np.array(layer["center"])
        half = np.array(layer["size"]) * 0.5
        result.append(
            {
                "label": layer["label"],
                "box": (np.r_[pos - half, pos + half] * 640).tolist(),
                "tint_error": model.tint_error(layer),
            }
        )
    return result


def run():
    old, new = Isolated(original=True), Isolated()
    assert set(old.classes) == set(new.classes)
    records = []
    folder = ROOT / "draws"
    folder.mkdir(parents=True, exist_ok=True)
    for idx, (group, text, seed, names) in enumerate(scenes(old.classes)):
        for model in (old, new):
            for surface in [False, True] if group == "tinted" else [False]:
                model.surface = surface
                variant = model.atlas + ("_surface" if surface else "")
                program = model.compile(text, seed)
                assert [r["label"] for r in program["layers"]] == names, text
                assert all(
                    bool(r["color"]) == (group == "tinted") for r in program["layers"]
                ), text
                program["resolution"] = 640
                photo = model.render(program)
                path = folder / f"{idx:04d}-{variant}.png"
                photo.save(path, compress_level=1)
                records.append(
                    {
                        "id": idx,
                        "group": group,
                        "text": text,
                        "seed": seed,
                        "variant": variant,
                        "path": str(path),
                        "targets": targets(program, model),
                        "program": program,
                        "rgb_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
                    }
                )
        if idx % 40 == 39:
            print("scenes", idx + 1, flush=True)
    (ROOT / "manifest.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )
    print("images", len(records), flush=True)


if __name__ == "__main__":
    run()
