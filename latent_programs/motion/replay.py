"""Render a list of edit commands from a saved stereo scene, without loading RGB."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .program import Command, Scene
from .view3d import ROOT, SOURCE, TARGET, camera, render


def main(path):
    plan = json.loads(Path(path).read_text())
    with np.load(ROOT / "fresh.npz") as f:
        data = {
            k: f[k]
            for k in (
                "ids",
                "R",
                "T",
                "source_hw",
                "focal_length",
                "principal_point",
                "distortion",
            )
        }
    i = data["ids"].tolist().index(plan["scene"])
    cameras = [camera(data, i, j) for j in SOURCE]
    queries = [camera(data, i, j) for j in TARGET]
    with np.load(ROOT / (data["ids"][i] + ".npz")) as z:
        scene = Scene(z["cloud"])
        origin = z["origin"]
        radius = float(z["radius"])
    cmds = []
    trace = []
    for row in plan["commands"]:
        args = row.copy()
        if "click" in args:
            xy = np.asarray(args.pop("click"), float)
            budget = int(args.pop("budget", 64))
            node, a, _ = scene.pick(origin, radius, cameras[0], xy, budget=budget)
            args["path"] = node if args.pop("tree", False) else f"@{a}/{budget}"
        cmd = Command(**args)
        cmds.append(cmd)
        trace.append({"command": args, "points": scene.select(cmd.path).tolist()})
    edited = scene.execute(cmds)
    sheet = Image.new("RGB", (1050, 635), "#f2f1ec")
    draw = ImageDraw.Draw(sheet)
    for row, cloud in enumerate((scene.base, edited)):
        for i, cam in enumerate(queries):
            img, _ = render(cloud, origin, radius, cameras, cam)
            x = 18 + i * 255
            y = 14 + row * 310
            label = "Edited" if row else "Original"
            draw.text(
                (x, y + 6),
                f"{label}    /    view {TARGET[i]}",
                fill="#192730",
                font=ImageFont.truetype("DejaVuSans.ttf", 20),
            )
            sheet.paste(Image.fromarray(img).resize((246, 246)), (x, y + 43))
    sheet.save(ROOT / "replay.png")
    (ROOT / "replay.json").write_text(
        json.dumps({"scene": plan["scene"], "trace": trace}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1])
