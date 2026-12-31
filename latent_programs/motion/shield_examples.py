"""Compare depth interventions for the best, median and worst MOVi-E scenes."""

import json

import numpy as np
from PIL import Image, ImageDraw

from . import locked, shield
from . import view3d as v
from .anchor_replay import GRAY, GREEN, ORANGE, PAPER, paste, text
from .shield_position import DEST
from .shield_replay import CACHE, load


def delta(case):
    return np.mean([f["depth"]["mae"] - f["base"]["mae"] for f in case["frames"]])


def main():
    scenes = sorted(json.loads(DEST.read_text())["scenes"], key=delta)
    im = Image.new("RGB", (1110, 1040), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 22, "Is the problem where the samples are?", 31, True)
    text(
        d,
        22,
        72,
        "MOVi-E    /    same point count, colors and confidence    /    reference depth used only for diagnosis",
        17,
        color=GRAY,
    )
    for x, label in enumerate(
        ("Reference", "Stereo", "Per-point weights", "Source depth")
    ):
        text(d, 22 + 270 * x, 122, label, 19, True)
    for i, (name, case) in enumerate(
        zip(
            ("Best", "Median", "Worst"),
            [scenes[0], scenes[len(scenes) // 2], scenes[-1]],
            strict=True,
        )
    ):
        key = case["key"]
        rec = json.loads((CACHE / (key + ".json")).read_text())
        scene, o, r, cams = load(rec)
        src = [cams[j] for j in v.SOURCE]
        t = 1
        j = v.TARGET[t]
        with np.load(CACHE / (key + ".npz")) as z:
            ref = z["rgb"][j]
        reposition = np.load(CACHE / (key + "_reference.npy"))[t]
        factors, _ = shield.gains(scene.base, o, r, src, cams[j])
        base, partial = [
            locked.draw(scene.base, o, r, src, cams[j], [], gain=factors[k])[0]
            for k in ("base", "partial")
        ]
        y = 156 + 278 * i
        for col, a in enumerate((ref, base, partial, reposition)):
            paste(im, (22 + 270 * col, y), a, size=244)
            if col == 0:
                text(d, 22, y + 250, f"{name}    /    scene {case['id']}", 16, True)
                continue
            m = ("base", "partial", "depth")[col - 1]
            mae = (
                rec["views"][t]["metrics"][m]
                if m == "partial"
                else case["frames"][t][m]
            )["mae"]
            assert abs(mae - v.metrics(ref, a)["mae"]) < 1e-5
            text(
                d,
                22 + 270 * col,
                y + 250,
                f"RGB error    {mae:.2f}",
                16,
                True,
                GRAY
                if col == 1
                else GREEN
                if mae < case["frames"][t]["base"]["mae"]
                else ORANGE,
            )
    text(
        d,
        22,
        1002,
        "Frame 11 throughout. Cases ranked by the change in mean error over all four views after repositioning.",
        17,
        color=GRAY,
    )
    im.save(CACHE / "geometry.png")


if __name__ == "__main__":
    main()
