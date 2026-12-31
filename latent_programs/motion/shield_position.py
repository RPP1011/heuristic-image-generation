"""Post hoc position interventions on the existing MOVi-E codes, for evaluation."""

import functools
import json
import operator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import resolve, source
from . import view3d as v
from .occlusion_movi import FRAMES
from .program import colors
from .shield_data import CACHE, DIGESTS
from .shield_replay import load
from .shield_report import paired

DEST = Path("run/motion_shield_position.json")


def relocate(cloud, o, r, cams, rgb, depth):
    """Retain color, confidence and origin tag, including any duplicate locations."""
    xyz = o + (cloud[:, :3].astype("f") - 127.5) * (r / 128)
    candidates = {m: cloud.copy() for m in ("plane", "depth", "shuffled")}
    clipped = {m: 0 for m in candidates}
    verified = 0
    rng = np.random.default_rng(871)
    consistent = 0
    for k, c in enumerate(cams):
        idx = np.flatnonzero((cloud[:, 5] >> 5) == k)
        points = xyz[idx]
        uv, z = c.project(points)
        # The original sweep only samples odd-numbered pixels.
        xy = (2 * np.rint((uv - 1) / 2) + 1).clip(1, 127).astype(int)
        x, y = xy.T
        color = np.rint(rgb[k, y, x] * (31 / 255)).astype(int)
        good = (colors(cloud[idx]) == color).all(1)
        verified += int(good.sum())
        distance = depth[k, y, x]
        consistent += int(
            (
                np.abs(distance - np.linalg.norm(points - c.center, axis=1))
                < 0.02 * distance
            ).sum()
        )
        rays = c.rays(xy)
        scale = distance / np.linalg.norm(rays, axis=1)
        nominal = (o - c.center) @ c.rotation[:, 2]
        for name, amount in (
            ("plane", np.full_like(z, nominal)),
            ("depth", scale),
            ("shuffled", rng.permutation(scale)),
        ):
            adjusted = c.center + rays * amount[:, None]
            keys = np.rint((adjusted - o) * (128 / r) + 127.5)
            use = good & (keys >= 0).all(1) & (keys < 256).all(1)
            clipped[name] += int((good & ~use).sum())
            candidates[name][idx[use], :3] = keys[use].astype(np.uint8)
    return candidates, {
        "total": len(cloud),
        "verified": verified,
        "consistent": consistent,
        "outside": clipped,
    }


def evaluate(shard):
    cv2.setNumThreads(1)
    assert source.get("test", shard) == DIGESTS[shard]
    records = []
    for i, item in enumerate(source.scenes("test", shard)):
        rec = json.loads((CACHE / f"{shard}_{i:02d}.json").read_text())
        assert rec["id"] == item["id"]
        scene, o, r, cams = load(rec)
        src = [cams[j] for j in v.SOURCE]
        idx = [FRAMES[j] for j in v.SOURCE]
        clouds, log = relocate(
            scene.base, o, r, src, item["rgb"][idx], item["depth"][idx]
        )
        frames = []
        example = []
        for j, record in zip(v.TARGET, rec["views"], strict=True):
            ref = item["rgb"][FRAMES[j]]
            metrics = {"base": record["metrics"]["base"]}
            for m, c in clouds.items():
                image, _ = resolve.render(c, o, r, src, cams[j])
                metrics[m] = v.metrics(ref, image)
                if m == "depth":
                    example.append(image)
            frames.append(metrics)
        np.save(CACHE / (rec["key"] + "_reference.npy"), np.stack(example))
        records.append(
            {"key": rec["key"], "id": item["id"], "trace": log, "frames": frames}
        )
    return records


def main():
    with ProcessPoolExecutor(2) as pool:
        scenes = functools.reduce(operator.iadd, pool.map(evaluate, DIGESTS), [])
    summary = {}
    for key in ("mae", "center_mae", "ssim"):
        x = {
            m: np.array([np.mean([f[m][key] for f in s["frames"]]) for s in scenes])
            for m in scenes[0]["frames"][0]
        }
        summary[key] = {
            m: {"mean": float(values.mean()), "minus_base": paired(values - x["base"])}
            for m, values in x.items()
        }
    print(summary)
    DEST.write_text(
        json.dumps({"summary": summary, "scenes": scenes}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
