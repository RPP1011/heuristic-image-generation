"""Render a quantized latent timeline. No pixel interpolation or per-frame inputs."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from joints.data import DEV as HOME_DEV
from joints.data import FRESH as HOME_HELD
from joints.draw import encode
from joints.observe import capture
from motion.front import draw
from tree.evaluate import appearance
from tree.probe import select
from tree.replay import orbit

from .commands import readings
from .read import DEV, HELD, Decoder
from .retarget import apply, mapping


def timeline(spec, k):
    keys = np.asarray(spec["keys"], dtype=float)
    if keys.ndim != 2 or keys.shape[1] != k + 2 or not np.isfinite(keys).all():
        raise ValueError("rows must contain frame, yaw and one byte per control")
    t = keys[:, 0]
    codes = keys[:, 2:]
    if t[0] != 0 or np.any(np.diff(t) <= 0) or np.any(t != np.rint(t)) or t[-1] >= 3600:
        raise ValueError(
            "expected increasing frame numbers from zero through at most 3599"
        )
    if np.any(codes != np.rint(codes)) or codes.min() < 0 or codes.max() > 255:
        raise ValueError("expected bytes")
    frames = np.arange(int(t[-1]) + 1)
    yaw = np.interp(frames, t, keys[:, 1])
    q = np.column_stack([np.interp(frames, t, c) for c in codes.T])
    return yaw, np.rint(q).astype(np.uint8)


def transfer(source, name, stride=12, yaw=115):
    a, b = select(source)[0], select(name)[0]
    idx = mapping(a, b)
    codes = apply(readings(source), idx)
    return {
        "model": name,
        "fps": 24,
        "keys": [[i * stride, yaw, *q] for i, q in enumerate(codes.tolist())],
        "source": source,
        "source_indices": idx.tolist(),
    }


def subject(name):
    if name in DEV + HELD:
        m, _ = select(name)
        return m, appearance(name, m)[0]
    if name in (*HOME_DEV, *HOME_HELD):
        from .household import calibration

        m = calibration(name)
        points, maps = capture(name, "start", 4, color=True)
        np.testing.assert_array_equal(m["points"], points[:, :3])
        return m, encode(points, maps)
    raise ValueError("unknown model")


def framing(dec, enc, yaws, values):
    # Set one projection scale and offset for the entire shot, never per frame.
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for yaw, q in zip(yaws, values, strict=True):
        xyz = dec.forward(q / 255.0)
        uv, _ = orbit(*enc[:2], yaw).project(xyz)
        low, high = np.minimum(low, uv.min(0)), np.maximum(high, uv.max(0))
    zoom = 106 / np.max(high - low)
    return float(zoom), 63.5 - zoom * ((low + high) * 0.5 - 63.5)


def render(spec, path):
    name = spec["model"]
    if path.suffix.lower() != ".mp4":
        raise ValueError("expected an MP4 path")
    fps = spec.get("fps", 24)
    if type(fps) is not int or not 1 <= fps <= 60:
        raise ValueError("invalid frame rate")
    m, enc = subject(name)
    dec = Decoder(m, limit=0)
    yaws, values = timeline(spec, len(m["codes"]))
    zoom, principal = framing(dec, enc, yaws, values)
    path.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "128x128",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=640:640:flags=neighbor",
        "-vcodec",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for yaw, q in zip(yaws, values, strict=True):
            points = dec.forward(q / 255.0)
            cam = orbit(*enc[:2], yaw)
            cam.focal *= zoom
            cam.principal = principal
            image, _ = draw(points, enc, cam)
            pipe.stdin.write(image.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("video encoding failed")
    trace = {
        "program": spec,
        "fps": fps,
        "native_size": 128,
        "zoom": zoom,
        "principal": principal.tolist(),
        "parents": m["parent"].tolist(),
        "screws": m["codes"].tolist(),
        "order": dec.order.tolist(),
        "frames": [
            [i, float(y), *q]
            for i, (y, q) in enumerate(zip(yaws, values.tolist(), strict=True))
        ],
    }
    path.with_suffix(".json").write_text(json.dumps(trace) + "\n")
    print(path, len(values), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--program", type=Path)
    inputs.add_argument("--transfer", nargs=2, choices=DEV + HELD)
    args = parser.parse_args()
    spec = (
        json.loads(args.program.read_text())
        if args.program
        else transfer(*args.transfer)
    )
    render(spec, args.out)
