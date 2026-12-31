"""Export a movable point model. Raw frames never enter the offline viewer."""

import base64
import json
from pathlib import Path

import numpy as np

from .data import DEV, FRESH, ROOT
from .draw import encode
from .infer import unpack
from .observe import capture


def export(name):
    fit = np.load(f"run/joint_{name}_12.npz")
    points, maps = capture(name, "start", 12, color=True)
    origin, radius, _, features = encode(points, maps)
    xyz = np.rint((points[:, :3] - origin) * 128 / radius + 127.5)
    active = np.unpackbits(fit["active"])[: len(points)].astype(bool)
    packed = np.column_stack([xyz, features]).astype("u1")
    packed[active, 3] |= 128
    r, t = unpack(fit["code"])
    center = np.linalg.pinv(np.eye(3) - r, rcond=1e-6) @ t
    shift = t - (np.eye(3) - r) @ center
    return {
        "id": name,
        "state": "Development" if name in DEV else "Held out",
        "origin": origin.tolist(),
        "radius": radius,
        "center": center.tolist(),
        "shift": shift.tolist(),
        "n": int(active.sum()),
        "code": fit["code"].tolist(),
        "cloud": base64.b64encode(packed.tobytes()).decode(),
    }


def main():
    stats = json.loads(Path("run/joint_results.json").read_text())["objects"]
    models = []
    for name in FRESH + DEV:
        model = export(name)
        model["scores"] = stats[name]["12"]
        models.append(model)
    html = (
        Path("joints/player.html")
        .read_text()
        .replace("__MODELS__", json.dumps(models, separators=(",", ":")))
    )
    (ROOT / "player.html").write_text(html)


if __name__ == "__main__":
    main()
