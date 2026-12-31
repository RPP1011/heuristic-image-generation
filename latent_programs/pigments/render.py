"""Render every color assignment. Verify each editable change before looking at a scene."""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image

from affinity.edits import png
from discovery.geometry import corners, decode
from discovery.review import tasks
from distinctive.data import ROOT as PRIOR
from distinctive.generate import plan as before
from quality.render import references

from .data import ROOT
from .generate import plan, strip, swatches
from .suite import trials


def digest(data):
    return hashlib.sha256(data).hexdigest()


def affected(group, flags):
    area = np.zeros((256, 256), bool)
    for node, flag in zip(group["parts"], flags, strict=True):
        if not flag:
            continue
        vertices = corners(group, node, {})
        x, y = (np.floor(vertices.min(0) / 4) * 4).astype(int).clip(0, 256)
        a, b = (np.ceil(vertices.max(0) / 4) * 4).astype(int).clip(0, 256)
        area[y:b, x:a] = True
    return area


def compare(z, baseline):
    assert len(z["groups"]) == len(baseline["groups"])
    assert z["groups"][0] == baseline["groups"][0]
    assert {k: v for k, v in z.items() if k != "groups"} == {
        k: v for k, v in baseline.items() if k != "groups"
    }
    result = []
    changed = []
    for g, old in zip(z["groups"][1:], baseline["groups"][1:], strict=True):
        assert {k: v for k, v in g.items() if k != "parts"} == {
            k: v for k, v in old.items() if k != "parts"
        }
        flags = []
        for p, q in zip(g["parts"], old["parts"], strict=True):
            assert {**p, "rgb": q["rgb"]} == q
            flags.append(p["rgb"] != q["rgb"])
        changed.append(flags)
        result.append([sum(flags), len(flags)])
    return result, changed


def render(job, *, planner=plan):
    cv2.setNumThreads(1)
    key, (text, s, orig), data = job
    name, pairs = strip(text)
    base = before(name, s)
    z = planner(text, s)
    counts, flags = compare(z, base)
    if len(pairs) == 2:
        for i in (0, 1):
            bits = text.split()
            # Drop exactly one modifier. A sibling's program is independently recomputed.
            del bits[0 if i == 0 else -2]
            alt = planner(" ".join(bits), s)
            assert alt["groups"][i + 1] == base["groups"][i + 1]
            assert alt["groups"][2 - i] == z["groups"][2 - i]
            assert alt["groups"][0] == z["groups"][0]
    image = decode(z)
    file = png(image)
    old = np.asarray(Image.open(io.BytesIO(data)))
    change = (image != old).any(2)
    delta = {
        "sha256": digest(file),
        "prior": orig,
        "unsupported": [
            m + " " + w for w, m in pairs if swatches()[w][m]["rgb"] is None
        ],
        "members": counts,
        "pixels": int(change.sum()),
        "mae": float(np.abs(image.astype("f") - old).mean()),
    }
    if len(pairs) == 1:
        mask = affected(z["groups"][1], flags[0])
        delta["footprint"] = int(mask.sum())
        delta["outside"] = int((change & ~mask).sum())
    else:
        centered = [
            {k: v for k, v in g.items() if k not in ("x", "y")} for g in z["groups"][1:]
        ]
        delta["sans_xy"] = digest(
            json.dumps(
                {**z, "groups": [z["groups"][0], *centered]}, separators=(",", ":")
            ).encode()
        )
    return key, file, delta


def unchanged(item):
    cv2.setNumThreads(1)
    key, (kind, t, s) = item
    prompt = " ".join(t)
    z = plan(prompt, s)
    assert z == before(prompt, s)
    if kind == "base":
        assert z == plan(prompt, s, lessons=False)
    return key, digest(png(decode(z)))


def run():
    references(ROOT, plan)
    jobs = json.loads((ROOT / "suite.json").read_bytes())
    assert jobs == trials()
    manifest = {}
    with (
        ProcessPoolExecutor(max_workers=3) as pool,
        ZipFile(PRIOR / "images.zip") as source,
        ZipFile(ROOT / "images.zip", "w") as target,
    ):
        inputs = [(k, t, source.read(t[2] + ".png")) for k, t in jobs.items()]
        for i, (key, image, row) in enumerate(pool.map(render, inputs, chunksize=3), 1):
            target.writestr(ZipInfo(key + ".png"), image)
            manifest[key] = row
            if i % 80 == 0:
                print("modified", i, flush=True)
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        original = json.loads((PRIOR / "manifest.json").read_bytes())
        records = {}
        for i, (key, sha) in enumerate(
            pool.map(unchanged, tasks().items(), chunksize=4), 1
        ):
            assert sha == original[key]["sha256"], key
            records[key] = sha
            if i % 100 == 0:
                print("preserved", i, flush=True)
        (ROOT / "preserved.json").write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    run()
