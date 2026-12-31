"""Render a viewer command with optional group tint. No simulator or target views."""

import argparse
import json

import numpy as np
from PIL import Image

from joints.draw import camera, draw

from .evaluate import appearance, mark
from .fit import DEV, HELD, ROOT
from .probe import select
from .program import compile_model, edit, levels


def orbit(origin, radius, yaw):
    theta = np.deg2rad(yaw)
    z = np.array([np.cos(theta), np.sin(theta), 0.32])
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    pose[:3, 3] = origin + z * (2.3 * radius)
    return camera(pose, 164.0, 128)


def interpret(command, yaw=30, highlight=None, renderer="original"):
    ident = command["model"]
    name = ident.removesuffix("_probe")
    if name not in DEV + HELD:
        raise ValueError("unknown model")
    model = compile_model(name)
    trace = {"command": command, "yaw": yaw, "highlight": highlight}
    if name != ident:
        model, trace["probe"] = select(name)
    action = np.asarray(command["action"], float)
    if (
        action.shape != model["parent"].shape
        or not ((action >= 0) & (action <= 1)).all()
    ):
        raise ValueError("each control requires a fraction between zero and one")
    posed = edit(model, action)
    encoding, _ = appearance(name, model)
    if highlight is not None:
        letters = "ABCD"[: len(action)]
        if len(highlight) != 1 or highlight not in letters:
            raise ValueError("highlight must specify an existing group letter")
        encoding = mark(encoding, model["masks"][letters.index(highlight)])
    trace.update(
        parent=model["parent"].tolist(),
        codes=model["codes"].tolist(),
        counts=model["masks"].sum(1).tolist(),
        order=np.argsort(-levels(model["parent"]), kind="stable").tolist(),
    )
    if renderer == "front":
        from motion.front import draw as render
    elif renderer == "original":
        render = draw
    else:
        raise ValueError("Unknown renderer")
    trace["renderer"] = renderer
    image, _ = render(posed, encoding, orbit(*encoding[:2], yaw))
    return image, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=json.loads)
    parser.add_argument("--yaw", type=float, default=30)
    parser.add_argument("--highlight")
    parser.add_argument("--renderer", choices=("original", "front"), default="original")
    args = parser.parse_args()
    frame, details = interpret(args.command, args.yaw, args.highlight, args.renderer)
    Image.fromarray(frame).save(ROOT / "replay.png")
    (ROOT / "replay.json").write_text(json.dumps(details, indent=2) + "\n")
    print(ROOT / "replay.png", ROOT / "replay.json")
