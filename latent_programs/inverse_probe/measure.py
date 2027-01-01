"""Read every saved scene back through the browser renderer, without RGB input."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path("cache/inverse_probe")
OUT = Path("run/inverse_probe")
SIZE = 160


FRAMES = Path("cache/inverse_frames")


def evaluate(frames=False):
    data_root = FRAMES if frames else DATA
    OUT.mkdir(parents=True, exist_ok=True)
    records = json.loads((data_root / "index.json").read_bytes())
    with subprocess.Popen(
        ["node", "inverse_probe/replay.mjs", "frames" if frames else "crops"],
        stdout=subprocess.PIPE,
    ) as proc:
        for i, r in enumerate(records):
            name = r["id"] + "-" + r["word"]
            mask = np.asarray(Image.open(data_root / (name + ".mask.png"))) > 0
            target = np.asarray(
                Image.open(data_root / (name + ".rgb.png")), dtype=float
            )
            assert mask.shape == (SIZE, SIZE) and mask.sum() == r["area"]
            for mode in ["base", "scene"]:
                data = proc.stdout.read(SIZE * SIZE * 4)
                if len(data) != SIZE * SIZE * 4:
                    raise ValueError(f"Incomplete render at {name} {mode}")
                rgba = np.frombuffer(data, np.uint8).reshape(SIZE, SIZE, 4)
                visible = rgba[:, :, 3] > 0
                rgb = rgba[:, :, :3]
                r[mode + "_iou"] = float(
                    (visible & mask).sum() / (visible | mask).sum()
                )
                r[mode + "_mae"] = float(np.abs(rgb[mask] - target[mask]).mean())
                Image.fromarray(rgb).save(
                    data_root / (name + "." + mode + ".png"), compress_level=1
                )
            if (i + 1) % 400 == 0:
                print("Replayed", i + 1, flush=True)
        assert not proc.stdout.read(1) and proc.wait() == 0
    assert (
        len(records) == (2000 if frames else 2418)
        and len({r["id"] for r in records}) == 2000
    )

    def summarize(rows):
        means = {
            k: float(np.mean([r[k] for r in rows]))
            for k in [
                "base_mae",
                "scene_mae",
                "base_iou",
                "scene_iou",
                "bytes",
                "regions",
            ]
        }
        scores = [r["scene_mae"] for r in rows]
        return {
            "count": len(rows),
            "better": sum(r["scene_mae"] < r["base_mae"] for r in rows),
            "mae_p10_p50_p90": np.percentile(scores, [10, 50, 90]).tolist(),
            **means,
        }

    words = sorted({r["word"] for r in records})
    assert len(words) == (1 if frames else 80)
    summary = {
        "overall": summarize(records),
        "images": len({r["id"] for r in records}),
        "scene_bytes": sum(r["bytes"] for r in records),
        "by_word": {
            w: summarize([r for r in records if r["word"] == w]) for w in words
        },
    }
    print(summary["overall"], summary["scene_bytes"])
    (data_root / "scores.json").write_text(json.dumps(records, indent=2) + "\n")
    (OUT / ("frames.json" if frames else "summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )


def pairs(dest, frames=False):
    data_root = FRAMES if frames else DATA
    rows = json.loads((data_root / "scores.json").read_bytes())
    rows.sort(key=lambda r: r["scene_mae"])
    sheet = Image.new("RGB", (2 * 540, 4 * 202 + 48), "#f6f5ef")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 14)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    for x in (20, 560):
        for i, name in enumerate(
            ["Full image", "Mean color", "Scene JSON"]
            if frames
            else ["Input crop", "Silhouette", "Scene JSON"]
        ):
            draw.text((x + i * 168, 14), name, font=bold, fill="#204e48")
    for i, q in enumerate([0.01, 0.10, 0.25, 0.40, 0.60, 0.75, 0.90, 0.99]):
        r = rows[round((len(rows) - 1) * q)]
        name = r["id"] + "-" + r["word"]
        x, y = 20 + i % 2 * 540, 48 + i // 2 * 202
        for j, mode in enumerate(["rgb", "base", "scene"]):
            with Image.open(data_root / (name + "." + mode + ".png")) as panel:
                sheet.paste(panel, (x + j * 168, y))
        title = f"{r['word']}  /  {r['id']}      {100 * q:.0f}th percentile     RGB error {r['base_mae']:.1f} → {r['scene_mae']:.1f}"
        draw.text(
            (x, y + 164), title.replace("1th ", "1st "), font=font, fill="#253530"
        )
    sheet.save(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", action="store_true")
    evaluate(parser.parse_args().frames)
