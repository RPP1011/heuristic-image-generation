"""Compare a new stereo rule against committed resolve scores."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motion import resolve
from motion import view3d as v
from stills import real

ROOT = Path("cache/stills")


def run(task):
    stage, name, i, baseline = task
    cv2.setNumThreads(1)
    with np.load(v.ROOT / f"{name}.npz", allow_pickle=False) as f:
        data = dict(f)
    cameras = [v.camera(data, i, j) for j in v.SOURCE]
    source = data["rgb"][i, list(v.SOURCE)]
    cloud, o, r = real.reconstruct(source, cameras)
    assert cloud.shape[0] <= 16384 and cloud.shape[1] == 6 and cloud.dtype == np.uint8
    assert baseline["sequence"] == str(data["ids"][i])
    frames = []
    for frame, j in zip(baseline["frames"], v.TARGET, strict=True):
        assert frame["index"] == j
        target = v.camera(data, i, j)
        current = resolve.render(cloud, o, r, cameras, target)[0]
        truth = data["rgb"][i, j]
        old = frame["metrics"]["candidate"]
        frames.append(
            {
                "index": j,
                "metrics": {"previous": old, "regularized": v.metrics(truth, current)},
            }
        )
        if j == 5:
            old_cloud, x, s = v.reconstruct(source, cameras)
            old_image = resolve.render(old_cloud["stereo"], x, s, cameras, target)[0]
            scores = v.metrics(truth, old_image)
            np.testing.assert_allclose(
                list(scores.values()), [old[k] for k in scores], atol=1e-4
            )
            row = np.concatenate((old_image, current, truth), axis=1)
    summary = resolve._means([f["metrics"] for f in frames])
    print(
        stage,
        i,
        round(summary["regularized"]["mae"] - summary["previous"]["mae"], 3),
        flush=True,
    )
    return {
        "sequence": baseline["sequence"],
        "points": len(cloud),
        "scores": summary,
        "frames": frames,
    }, row


def compare(pool, stage, name, ref):
    tasks = [(stage, name, i, scene) for i, scene in enumerate(ref["sequences"])]
    rows, images = zip(*pool.map(run, tasks), strict=True)
    boot = np.random.default_rng(412).integers(len(rows), size=(10000, len(rows)))
    gains = {}
    for k in ("mae", "center_mae", "ssim", "psnr"):
        sign = 1 if k in ("ssim", "psnr") else -1
        delta = sign * np.array(
            [s["scores"]["regularized"][k] - s["scores"]["previous"][k] for s in rows]
        )
        gains[k] = {
            "gain": float(delta.mean()),
            "wins": int((delta > 0).sum()),
            "interval": np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist(),
        }
    stats = {
        "mean": resolve._means([s["scores"] for s in rows]),
        "paired": gains,
        "sequences": rows,
    }
    print(stage, stats["mean"], gains, flush=True)
    return stats, images


def sheet(blocks):
    canvas = Image.new("RGB", (612 * len(blocks) + 16, 1306), "#f2f4f0")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, line, size=14, bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        pen.text((x, y), line, font=font, fill="#183638")

    text(20, 12, "Novel views from RGB stereo", 25, True)
    text(20, 54, "View 05 · Eight source frames · 16,384 points · Same renderer")
    for b, (name, rows) in enumerate(blocks.items()):
        x = 18 + 612 * b
        text(x, 92, name.capitalize(), 18, True)
        for col, title in enumerate(("Previous", "Regularized", "Reference")):
            text(x + 184 + 138 * col, 127, title, 14, True)
        for i, row in enumerate(rows):
            y = 154 + 142 * i
            text(x, y + 54, row[0]["sequence"], 13)
            for j, img in enumerate(np.split(row[1], 3, axis=1)):
                canvas.paste(Image.fromarray(img), (x + 184 + 138 * j, y))
    canvas.save(ROOT / "real.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    ref = json.loads(Path("run/motion_resolve.json").read_text())
    assert tuple(ref["source"]) == v.SOURCE and tuple(ref["target"]) == v.TARGET
    report = {
        "rule_sha256": hashlib.sha256(Path(real.__file__).read_bytes()).hexdigest(),
        "source": v.SOURCE,
        "target": v.TARGET,
        "baseline": "run/motion_resolve.json candidate",
        "bootstrap": "Positive gains favor regularized. 10000 resamples over sequences, seed 412, paired 95% percentile interval.",
    }
    blocks = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for stage, name in [("development", "real"), ("confirmation", "fresh")]:
            if stage == "confirmation" and not args.confirm:
                break
            result, images = compare(pool, stage, name, ref[stage])
            report[stage] = result
            blocks[stage] = list(zip(result["sequences"], images, strict=True))
    if args.confirm:
        Path("run/stills_real.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        sheet(blocks)


if __name__ == "__main__":
    main()
