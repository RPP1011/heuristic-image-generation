"""Export a local single-frame decoder with calibrated data and no stored images."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .video import Decoder, draw, orbit, subject, timeline

ROOT = Path("cache/transfer_pose")
HERE = Path(__file__).parent


def pack(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def export(name, label):
    trace = json.loads((ROOT / (name + ".json")).read_text())
    spec = trace["program"]
    m, enc = subject(spec["model"])
    dec = Decoder(m, limit=0)
    yaw, values = timeline(spec, len(dec.axes))
    o, r, cams, features = enc
    return {
        "name": label,
        "x": pack(dec.x, "<f8"),
        "masks": pack(dec.mask, "u1"),
        "color": pack(features, "u1"),
        "count": len(dec.x),
        "axes": [[p.tolist() for p in axis] for axis in dec.axes],
        "order": dec.order.tolist(),
        "origin": o.tolist(),
        "radius": float(r),
        "centers": [c.center.tolist() for c in cams],
        "zoom": trace["zoom"],
        "principal": trace["principal"],
        "keys": spec["keys"],
        "length": len(values),
    }, (enc, dec, yaw, values)


def main(check):
    cv2.setNumThreads(1)
    pairs = [
        export(a, b)
        for a, b in (
            ("program", "Panda arm"),
            ("chair", "Folding chair"),
            ("retarget", "xArm"),
        )
    ]
    source = (HERE / "frame.js").read_text()
    models = json.dumps([x for x, _ in pairs], allow_nan=False, separators=(",", ":"))
    template = (HERE / "frame.html").read_text()
    out = ROOT / "inspect.html"
    out.write_text(
        template.replace("/*DECODER*/", source).replace("/*MODELS*/", models)
    )
    print(out, out.stat().st_size)
    if not check:
        return
    tests = []
    expected = []
    for i, (model, (enc, dec, yaw, values)) in enumerate(pairs):
        for j in np.linspace(0, len(yaw) - 1, 5, dtype=int):
            camera = orbit(*enc[:2], yaw[j])
            camera.focal *= model["zoom"]
            camera.principal = np.asarray(model["principal"])
            rgb, _ = draw(dec.forward(values[j] / 255.0), enc, camera)
            tests.append([i, int(j), float(yaw[j]), values[j].tolist()])
            expected.append(rgb)
    script = (
        source
        + """
    const [models,tests]=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    for(const [i,j,yaw,q] of tests){
      const m=unpack(models[i]),v=pose(m,j);
      if(Math.abs(v[0]-yaw)>1e-6||v.slice(1).some((x,k)=>x!==q[k]))throw Error("pose");
      const {rgb}=render(m,v);
      process.stdout.write(Buffer.from(rgb));
    }
    """
    )
    data = subprocess.check_output(
        ["node", "-e", script],
        input=("[" + models + "," + json.dumps(tests) + "]").encode(),
    )
    measured = np.frombuffer(data, dtype=np.uint8).reshape(-1, 128, 128, 3)
    error = np.abs(measured.astype(int) - expected)
    print(
        "frames",
        len(measured),
        "different pixels",
        np.any(error, axis=-1).sum(axis=(1, 2)),
        "max",
        error.max(),
    )
    assert error.max() <= 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
