"""Build an offline inspector for every held-out click, forecast, and camera."""

import base64
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from motion.front import draw
from tree.evaluate import iou, mark, project
from tree.viewer import NAMES

from .evaluate import encoding
from .learn import HELD, ROOT, load_tracks
from .program import predict, prepare
from .select import matched, region


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def export(row):
    name = row["name"]
    m = prepare(name)
    enc, f = encoding(m, name)
    tr = load_tracks(name)
    with np.load(ROOT / f"{name}_eval.npz") as scene:
        poses = scene["cameras"]
        links = scene["query"]
        images = scene["images"]
    model = {
        "id": name,
        "name": NAMES[name],
        "groups": len(row["groups"]),
        "samples": len(m["xyz"]),
        "requests": [],
    }
    model["frames"] = []
    frames = []
    model["crop"] = []
    for j in range(3, 9):
        y = predict(m, j // 3)
        cam = project(poses[j], f)
        base, support = draw(y, enc, cam)
        # Common framing for display only. All scores use the complete frame.
        rows, cols = np.where(support | (links[j] >= 0))
        side = max(np.ptp(cols) + 12, 1.5 * (np.ptp(rows) + 12))
        model["crop"].append(
            [
                float(side),
                (float(cols.min()) + cols.max().item() + 1) / 2,
                (float(rows.min()) + rows.max().item() + 1) / 2,
            ]
        )
        frames.append((j, y, cam, base))
        model["frames"].append(png(base))
    for k, query in enumerate(row["queries"]):
        seed = int(m["neighbor"][query["index"]])
        group = int(m["part"][seed])
        region_mask, _ = region(tr, seed)
        choices = {
            "part": m["part"] == group,
            "space": m["space"] == m["space"][seed],
            "query": region_mask,
            "nearest": matched(tr[0], seed, region_mask.sum()),
        }
        record = {
            "sample": query["sample"],
            "seed": seed,
            "group": group,
            "reference": [],
            "methods": {},
        }
        targets = []
        for j, _, _, _ in frames:
            true = np.isin(links[j], query["links"])
            targets.append(true)
            reference = np.where((links[j] >= 0)[:, :, None], images[j], 232)
            reference[true] = [250, 0, 124]
            record["reference"].append(png(reference))
        for method, flags in choices.items():
            active = flags[m["neighbor"]]
            tint = mark(enc, active)
            out = {
                "n": int(active.sum()),
                "anchors": int(flags.sum()),
                "images": [],
                "scores": [],
            }
            for (_, y, cam, base), true in zip(frames, targets, strict=True):
                image, mask = draw(y, tint, cam)
                change = mask & (np.abs(image.astype(int) - base).max(2) >= 32)
                out["images"].append(png(image))
                out["scores"].append(iou(change, true))
            record["methods"][method] = out
        record["code"] = m["part_codes"][group].tolist()
        record["root"] = int(m["roots"][group])
        model["requests"].append(record)
    print(name, len(model["requests"]), flush=True)
    return model


def main():
    results = json.loads(Path("run/passive_results.json").read_text())
    rows = [r for r in results["robots"] if r["name"] in HELD]
    with ProcessPoolExecutor(max_workers=3) as pool:
        models = list(pool.map(export, rows))
    template = Path(__file__).with_suffix(".html").read_text()
    (ROOT / "viewer.html").write_text(
        template.replace(
            "/*DATA*/[]", json.dumps(models, separators=(",", ":"), allow_nan=False)
        )
    )


if __name__ == "__main__":
    main()
