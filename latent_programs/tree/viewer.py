"""Export inferred point memberships and recursive rigid commands for offline replay.

From latent_programs run python -m tree.viewer [kuka a1 ...]. With no names,
include each available compiled model. With --probe, also read the extra
depth observation and include any revised models. Evaluation assets stay separate.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from joints.infer import unpack

NAMES = {
    "kuka": "KUKA iiwa",
    "a1": "A1",
    "panda": "Panda",
    "xarm": "xArm",
    "aliengo": "AlienGo",
    "laikago": "Laikago",
    "cheetah": "Mini Cheetah",
    "vision": "Vision 60",
}
ROOT = Path("cache/tree")


def _order(parents):
    """Stable deepest-first order. Reject loops before exporting any script."""
    depth = []
    for i in range(len(parents)):
        seen = set()
        while i != -1:
            if not 0 <= i < len(parents) or i in seen:
                raise ValueError("expected a forest of control indices")
            seen.add(i)
            i = parents[i]
        depth.append(len(seen))
    return sorted(range(len(depth)), key=lambda j: -depth[j])


def _command(code):
    """Match the principal rotation and axial displacement in joints.draw.transform."""
    r, t = unpack(code)
    center = np.linalg.pinv(np.eye(3) - r, rcond=1e-6) @ t
    shift = t - (np.eye(3) - r) @ center
    return {
        "code": code.tolist(),
        "rotation": Rotation.from_matrix(r).as_rotvec().tolist(),
        "center": center.tolist(),
        "shift": shift.tolist(),
    }


def export(name, revised=False):
    with np.load(ROOT / f"{name}.npz", allow_pickle=False) as f:
        points, codes, masks, parents = (
            f[k] for k in ("points", "codes", "masks", "parent")
        )
    if revised:
        from .probe import select

        chosen, _ = select(name)
        masks, parents = chosen["masks"], chosen["parent"]
    k, n = len(codes), len(points)
    if not (
        k in (3, 4)
        and n
        and points.shape == (n, 6)
        and codes.shape == (k, 6)
        and masks.shape == (k, n)
        and parents.shape == (k,)
    ):
        raise ValueError(f"invalid point or control dimensions in {name}")
    if not np.isfinite(points).all() or not np.isin(masks, [0, 1]).all():
        raise ValueError("expected finite positions, colors and binary memberships")
    # Ten bytes per point. Keep the original millimetre coordinates, expanded
    # RGB bytes and inclusive membership bits. A point may have several bits.
    xyz = np.rint(points[:, :3] * 1000)
    if not ((xyz >= -32768) & (xyz <= 32767)).all():
        raise ValueError("positions exceed signed 16-bit range in millimetres")
    records = np.empty((n, 10), dtype=np.uint8)
    records[:, :6] = xyz.astype("<i2").view("u1").reshape(n, 6)
    records[:, 6:9] = np.rint(points[:, 3:]).clip(0, 255)
    records[:, 9] = np.packbits(masks.astype(bool), axis=0, bitorder="little")[0]
    return {
        "id": name + ("_probe" if revised else ""),
        "name": NAMES[name] + (" · extra view" if revised else ""),
        "split": "Follow-up"
        if revised
        else "Development"
        if name in ("kuka", "a1")
        else "Held out",
        "commands": [_command(code) for code in codes],
        "parents": parents.tolist(),
        "order": _order(parents.tolist()),
        "cloud": base64.b64encode(records.tobytes()).decode("ascii"),
    }


def page(models):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(models, separators=(",", ":"), allow_nan=False)
    return template.replace("/*MODELS*/[]", data)


def main():
    names = [n for n in sys.argv[1:] if n != "--probe"] or [
        n for n in NAMES if (ROOT / f"{n}.npz").exists()
    ]
    if not names or any(n not in NAMES for n in names):
        raise SystemExit("Expected fitted models from: " + ", ".join(NAMES))
    models = []
    for name in names:
        model = export(name)
        models.append(model)
        if "--probe" in sys.argv:
            revised = export(name, True)
            if revised["parents"] != model["parents"]:
                models.append(revised)
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / "viewer.html"
    dest.write_text(page(models))
    print(dest, len(models), "models", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
