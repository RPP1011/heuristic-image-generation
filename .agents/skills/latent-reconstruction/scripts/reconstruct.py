"""Refit the frozen tabby or reconstruct a new full view with explicit geometry."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path.cwd()
if (ROOT / "latent_programs/tabby").is_dir():
    ROOT = ROOT / "latent_programs"
if not (ROOT / "tabby/program.py").is_file() or not (ROOT / "run/book.npy").is_file():
    raise SystemExit(
        "Run from the project root or latent_programs with run/book.npy available."
    )
sys.path.insert(0, str(ROOT))

from confluence.code import decode
from tabby.fit import dump
from tabby.patterns import coverage, pattern_for
from tabby.program import (
    N,
    S,
    compile_scene,
    edited,
    render,
    samples,
    shadow_field,
    signal,
    terms,
    transform,
    visibility,
)
from tabby.refine import follow


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def reference(path):
    with Image.open(path) as im:
        src = ImageOps.exif_transpose(im).convert("RGB")
    a = ImageOps.contain(src, (N, N), Image.Resampling.LANCZOS)
    x, y = (N - a.width) // 2, (N - a.height) // 2
    frame = np.full((N, N, 3), [241, 237, 222], np.uint8)
    frame[y : y + a.height, x : x + a.width] = np.asarray(a)
    return frame, [v / S for v in (x, y, x + a.width, y + a.height)]


def benchmark(out, source):
    # Run the original modules in a private working tree. No fixture is overwritten.
    for rel in [
        "run/book.npy",
        "codec.py",
        "confluence/code.py",
        "tabby/geometry.json",
    ]:
        (out / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / rel, out / rel)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    )

    def run(module, *args):
        subprocess.run(
            [sys.executable, "-B", "-m", module, *args], env=env, cwd=out, check=True
        )

    result = out / "run/tabby"
    if source:
        run("tabby.fit", str(source))
        ref = out / "run/one_to_one/reference.png"
        ref.parent.mkdir(exist_ok=True)
        with Image.open(source) as image:
            image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS).save(ref)
        if (result / "scene.json").read_bytes() != (
            ROOT / "run/tabby/scene.json"
        ).read_bytes():
            raise ValueError(
                "Refit differs from the frozen scene. Compare numeric dependencies before claiming parity."
            )
    else:
        result.mkdir(parents=True)
        shutil.copyfile(ROOT / "run/tabby/scene.json", result / "scene.json")
    run(
        "tabby.program",
        result / "scene.json",
        result / "tabby.png",
        "--tokens",
        result / "tokens.json",
    )
    replay = decode(read(result / "tokens.json"))
    np.testing.assert_array_equal(
        replay, np.asarray(Image.open(ROOT / "run/tabby/tabby.png"))
    )
    run("tabby.check")
    print("Verified cat replay and head, body and tail edits in", result)


def fit_scene(scene, ref):
    """Use the tabby basis and guide search, without cat-specific names or gains."""
    gray = cv2.GaussianBlur(
        cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype("f"), (3, 3), 0.9
    )
    ids = visibility(scene)
    cast = shadow_field(scene, ids)
    visible = set()
    for name, o, ij, xy in samples(scene, ids):
        visible.add(name)
        if "section" in o:
            continue
        mat = transform(o["parent"], scene["groups"])
        signs = o.pop("polarity", {})
        if signs and not np.allclose(mat, np.eye(3)):
            raise ValueError(
                f"{name}: fit guides in the reference pose with identity transforms"
            )
        for key, sign in signs.items():
            if sign not in (-1, 1) or key not in o.get("marks", {}):
                raise ValueError(
                    f"{name}: polarity must identify a named mark and be -1 or 1"
                )
            o["marks"][key] = follow(gray, o["marks"][key], sign)
        cols = terms(o, xy, ij, cast)
        y = ref[ij].astype(float)
        pattern = pattern_for(scene, o)
        if pattern is not None:
            step = 1 / (S * np.linalg.norm(mat[:2, 0]))
            amount = coverage(pattern, xy, step)
            cols["base"] = 1 - amount
            y -= amount[:, None] * pattern[0]["color"]
        design = np.stack(list(cols.values()), axis=1)
        penalties = {
            "base": 0.02,
            "across": 1.2,
            "down": 1.2,
            "bend_x": 3.2,
            "bend_y": 3.2,
            "twist": 3.2,
        }
        reg = np.diag([penalties.get(k, 1.75) for k in cols])
        coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
        o["tone"] = {
            k: v.round().astype(int).tolist() for k, v in zip(cols, coef, strict=True)
        }
    hidden = sorted(set(scene["surfaces"]) - visible)
    for name in hidden:
        o = scene["surfaces"][name]
        if "section" not in o and "tone" not in o:
            raise ValueError(
                f"{name} is hidden. Supply a tone for disocclusion or correct the geometry."
            )
    return hidden


def reconstruct(out, scene, ref, bounds, patch):
    hidden = fit_scene(scene, ref)
    (out / "scene.json").write_text(dump(scene))
    scene = read(out / "scene.json")
    tokens = compile_scene(scene)
    (out / "tokens.json").write_text(json.dumps(tokens, separators=(",", ":")) + "\n")
    decoded = decode(read(out / "tokens.json"))
    reversed_scene = {**scene, "surfaces": dict(reversed(scene["surfaces"].items()))}
    if compile_scene(reversed_scene) != tokens:
        raise ValueError("Visibility depends on JSON order")
    target = np.asarray(
        Image.fromarray(ref).resize((256, 256), Image.Resampling.LANCZOS)
    )
    y, x = np.mgrid[:256, :256] + 0.5
    l, t, r, b = bounds
    valid = (x >= l) & (x < r) & (y >= t) & (y < b)
    report = {
        "frame_bounds": bounds,
        "hidden_surfaces": hidden,
        "scene_bytes": (out / "scene.json").stat().st_size,
        "groups": len(scene["groups"]),
        "surfaces": len(scene["surfaces"]),
        "mae": {},
    }
    direct = signal(scene).round().astype("uint8")
    for key, image in [
        ("direct", direct),
        ("decoded", decoded),
        ("no_marks", render(scene, marks=False, texture=False)),
        ("no_grain", render(scene, texture=False)),
    ]:
        Image.fromarray(image).save(out / (key + ".png"))
        report["mae"][key] = float(
            np.abs(image[valid].astype(float) - target[valid]).mean()
        )
    err = np.abs(decoded.astype(float) - target).mean(2)
    Image.fromarray(np.clip(err * 3, 0, 255).astype("uint8")).save(out / "error_x3.png")
    if patch:
        change = read(patch)
        moved = render(edited(scene, change))
        save(out / "edit.patch.json", change)
        Image.fromarray(moved).save(out / "edited.png")
        report["edit_changed_pixels"] = int(np.any(decoded != moved, axis=2).sum())
        if not report["edit_changed_pixels"]:
            raise ValueError("The proposed edit had no visible effect")
    save(out / "report.json", report)
    print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["cat", "replay", "prepare", "fit"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--geometry", type=Path)
    cli.add_argument("--patch", type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    source = args.source.resolve() if args.source else None
    geometry = args.geometry.resolve() if args.geometry else None
    patch = args.patch.resolve() if args.patch else None
    if args.mode == "cat" and not source:
        source = ROOT / "cache/one_to_one/check.jpg"
    if args.mode != "replay" and (source is None or not source.is_file()):
        cli.error(
            "Missing --source. Use replay to verify the published cat without its JPEG."
        )
    if args.mode == "fit" and (geometry is None or not geometry.is_file()):
        cli.error("Supply a geometry JSON with --geometry")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        cli.error("Choose a new or empty --out directory to preserve earlier work")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    if args.mode in ("cat", "replay"):
        benchmark(out, source if args.mode == "cat" else None)
        return
    ref, bounds = reference(source)
    if args.mode == "prepare":
        Image.fromarray(ref).save(out / "reference.png")
        save(out / "bounds.json", {"scene_units": 256, "source_bounds": bounds})
        print("Full image bounds in scene units", bounds)
    else:
        reconstruct(out, read(geometry), ref, bounds, patch)


if __name__ == "__main__":
    main()
