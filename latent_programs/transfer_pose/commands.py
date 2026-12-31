"""Program the calibrated decoder using byte-valued pose readings and overrides."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from motion.front import draw
from tree.evaluate import appearance
from tree.probe import select
from tree.replay import orbit

from .read import DEV, HELD, ROOT, Decoder, quantize
from .transport import forecast


def readings(name, method="tree"):
    path = "run/pose_color_add.json" if method == "add" else "run/pose_color_fresh.json"
    return np.asarray(
        json.loads(Path(path).read_text())["robots"][name]["codes"], dtype=np.uint8
    )


def at(codes, t):
    if not 0 <= t <= 12:
        raise ValueError("frame must be between 0 and 12")
    if t < len(codes):
        return codes[t].copy()
    return quantize(forecast(codes.astype(float) / 255.0, t - len(codes) + 1))


def override(q, replace):
    out = q.copy()
    for key, value in replace.items():
        if (
            key not in list("ABCD"[: len(q)])
            or type(value) is not int
            or not 0 <= value <= 255
        ):
            raise ValueError("expected a control letter and a byte")
        out[ord(key) - 65] = value
    return out


def render(command):
    name = command["model"]
    if name not in DEV + HELD:
        raise ValueError("unknown model")
    m, _ = select(name)
    dec = Decoder(m, limit=0)
    enc, _ = appearance(name, m)
    before = at(readings(name), command["frame"])
    after = override(before, command.get("set", {}))
    xyz = dec.forward(after / 255.0)
    image, _ = draw(xyz, enc, orbit(*enc[:2], float(command.get("yaw", 120))))
    return image, {
        "command": command,
        "before": before.tolist(),
        "after": after.tolist(),
        "codes": m["codes"].tolist(),
        "parents": m["parent"].tolist(),
        "order": dec.order.tolist(),
    }


if __name__ == "__main__":
    image, trace = render(json.loads(sys.argv[1]))
    ROOT.mkdir(exist_ok=True, parents=True)
    Image.fromarray(image).save(ROOT / "edit.png")
    (ROOT / "edit.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(trace)
