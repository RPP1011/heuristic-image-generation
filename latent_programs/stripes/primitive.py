"""Estimate a reusable stripe binding from spatial samples, then exercise the zebra scene."""

import json
from pathlib import Path

import numpy as np

DEST = Path("run/stripe_pattern")


def infer(xy, value):
    """Fit angle, period, phase and mild bending to local scalar observations.

    xy is in the binding's rest frame. Positive contrast denotes a stripe.
    The caller supplies the region and the stripe hypothesis.
    """
    xy = np.asarray(xy, dtype=float)
    value = np.asarray(value, dtype=float)
    if value.ndim != 1 or xy.shape != (len(value), 2) or len(value) < 12:
        raise ValueError("Expected at least twelve 2D locations and scalar samples")
    if not np.isfinite(xy).all() or not np.isfinite(value).all():
        raise ValueError("Non-finite sample")
    if np.ptp(value) < 1e-6:
        raise ValueError("No contrast")
    if len(value) > 1800:
        idx = np.random.default_rng(14).choice(len(value), size=1800, replace=False)
        xy, value = xy[idx], value[idx]
    # Discount the direction of gradual illumination without imposing any
    # object-specific path, part names, orientation or position.
    plane = np.column_stack([np.ones(len(value)), xy])
    y = value - plane @ np.linalg.lstsq(plane, value, rcond=None)[0]
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("No periodic contrast")

    def best(angles, pitches, bends):
        grid = np.array(np.meshgrid(angles, pitches, bends)).reshape(3, -1).T
        score = -1
        for block in np.array_split(grid, (len(grid) + 95) // 96):
            a, pitch, bend = block.T
            c, s = np.cos(np.deg2rad(a)) / pitch, np.sin(np.deg2rad(a)) / pitch
            u = xy @ np.array([c, -s])
            v = xy @ np.array([s, c])
            enough = np.ptp(v, axis=0) >= 1.6
            t = v + bend * np.sin(u * np.pi / 2)
            z = y @ np.exp(2j * np.pi * t)
            energy = np.where(enough, np.abs(z), -1)
            i = energy.argmax()
            if energy[i] > score:
                score = energy[i]
                params = a[i], pitch[i], bend[i], -np.angle(z[i]) / (2 * np.pi)
        if score < 0:
            raise ValueError("Insufficient span")
        return params

    a, pitch, _, _ = best(np.arange(0, 180, 5), np.geomspace(2.5, 28, 43), [0])
    a, pitch, bend, phase = best(
        a + np.arange(-5, 6),
        pitch * np.linspace(0.94, 1.06, 13),
        np.arange(-4, 5) * 0.05,
    )
    return {
        "angle": int(a),
        "pitch": round(float(pitch), 2),
        "phase": round(float(phase), 3),
        "bend": round(float(bend), 2),
    }


def base_scene(folder):
    original = json.loads((folder / "scene.json").read_text())
    # Reuse only the old non-band geometry and tones. Keep the earlier
    # example and evaluation intact. Supplied coat labels come from the rig.
    coat = set(json.loads(Path("stripes/geometry.json").read_text())["striped"])
    scene = {
        **original,
        "surfaces": {
            k: dict(v) for k, v in original["surfaces"].items() if "_band_" not in k
        },
    }
    return scene, coat


def make():
    from PIL import Image

    from tabby.check import ids
    from tabby.program import S, samples, signal, visibility

    from .fit import OUT, SOURCE, reference

    original = json.loads((OUT / "scene.json").read_text())
    scene, coat = base_scene(OUT)
    ref = reference(SOURCE)
    owner = visibility(scene)
    bright = []
    for name, obj, ij, xy in samples(scene, owner):
        if name not in coat:
            continue
        colors = ref[ij].astype(float)
        pivot = scene["groups"][obj["parent"]]["pivot"]
        obj["pattern"] = {"use": "coat", **infer(xy - pivot, colors.mean(1))}
        bright.append(colors)
    assert len(bright) == len(coat)
    color = np.rint(np.percentile(np.vstack(bright), 90, axis=0)).astype(int).tolist()
    scene["patterns"] = {
        "coat": {"type": "stripes", "color": color, "pitch": 12, "duty": 0.38}
    }

    # Same authored geometry in all three views. The plain control is the
    # original dark coat without its light marks, with no re-fitting.
    plain = {
        **scene,
        "surfaces": {
            k: {i: x for i, x in v.items() if i != "pattern"}
            for k, v in scene["surfaces"].items()
        },
    }
    del plain["patterns"]
    mask = ids(scene, "zebra").reshape(256, S, 256, S).mean((1, 3)) > 0.5
    target = reference(SOURCE, 256).astype(float)
    DEST.mkdir(exist_ok=True, parents=True)

    def dump(data):
        return json.dumps(data, separators=(",", ":"), allow_nan=False)

    stats = {}
    for label, program in [("plain", plain), ("shared", scene), ("outlined", original)]:
        field = signal(program)
        Image.fromarray(field.round().astype("uint8")).save(DEST / (label + ".png"))
        stats[label] = {
            "scene_bytes": len(dump(program).encode()),
            "surfaces": len(program["surfaces"]),
            "animal_mae": float(abs(field - target)[mask].mean()),
        }
    stats["bindings"] = len(coat)
    stats["animal_pixels"] = int(mask.sum())
    (DEST / "scene.json").write_text(dump(scene) + "\n")
    (DEST / "report.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    make()
