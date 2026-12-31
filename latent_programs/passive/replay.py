"""Program a color or motion edit with no evaluation file or simulator."""

import json
import sys

import numpy as np
from PIL import Image

from joints.draw import transform
from motion.front import draw
from tree.replay import orbit

from .evaluate import encoding
from .learn import DEV, HELD, ROOT
from .program import predict, prepare


def paint(enc, mask, rgb):
    q = np.asarray(rgb, float)
    if q.shape != (3,) or not ((q >= 0) & (q <= 255)).all():
        raise ValueError("RGB must be three channel values from 0 through 255")
    f = enc[-1].copy()
    word = np.rint(q * 31 / 255).astype(int) @ [1024, 32, 1]
    f[mask, :2] = [word >> 8, word & 255]
    return (*enc[:-1], f)


def render(command):
    name = command["model"]
    if name not in DEV + HELD:
        raise ValueError("Unknown capture")
    m = prepare(name)
    group = int(command["group"])
    if not 0 <= group < len(m["roots"]):
        raise ValueError("Unknown group")
    horizon = float(command.get("steps", 1))
    flags = m["part"][m["neighbor"]] == group
    xyz = predict(m, horizon)
    if "code" in command:
        code = np.asarray(command["code"])
        if (
            code.shape != (6,)
            or code.dtype.kind not in "iu"
            or not ((code >= -32768) & (code <= 32767)).all()
        ):
            raise ValueError("Expected six int16 values")
        xyz[flags] = transform(m["xyz"], flags, code, horizon)[flags]
    else:
        code = m["part_codes"][group]
    enc, _ = encoding(m, name)
    if "rgb" in command:
        enc = paint(enc, flags, command["rgb"])
    image, _ = draw(xyz, enc, orbit(*enc[:2], float(command.get("yaw", 30))))
    trace = {
        "command": command,
        "points": int(flags.sum()),
        "root": int(m["roots"][group]),
        "original": m["part_codes"][group].tolist(),
        "applied": code.tolist(),
    }
    return image, trace


if __name__ == "__main__":
    image, trace = render(json.loads(sys.argv[1]))
    Image.fromarray(image).save(ROOT / "replay.png")
    (ROOT / "replay.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(trace)
