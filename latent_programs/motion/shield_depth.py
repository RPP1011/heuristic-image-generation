"""Post hoc MOVi-E depth interventions. Evaluation only, no changes to the editor."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import locked, source
from . import view3d as v
from .occlusion_movi import FRAMES
from .shield_data import CACHE, DIGESTS
from .shield_replay import load
from .shield_report import paired

DEST = Path("run/motion_shield_depth.json")


def evaluate(record, item):
    if record["id"] != item["id"]:
        raise ValueError("wrong scene")
    scene, o, r, cams = load(record)
    cloud = scene.base
    src = [cams[j] for j in v.SOURCE]
    xyz = o + (cloud[:, :3].astype("f") - 127.5) * (r / 128)
    frames = []
    for j, stored in zip(v.TARGET, record["views"], strict=True):
        target = cams[j]
        t = FRAMES[j]
        keep, uv, code, w, _ = locked._prepare(cloud, o, r, src, target)
        x, y = np.rint(uv).astype(int).T
        actual = item["depth"][t, y, x]
        distance = np.linalg.norm(xyz[keep] - target.center, axis=1)
        behind = actual < 0.98 * distance
        ahead = actual > 1.02 * distance
        consistent = ~(behind | ahead)
        err = np.abs(code * (255 / 31) - item["rgb"][t, y, x]).mean(1)
        groups = {}
        from .partial import prepare

        multiplier = (1 - prepare(cloud, o, r, src, target)[0][keep]) ** 4
        for label, mask in (
            ("behind", behind),
            ("ahead", ahead),
            ("consistent", consistent),
        ):
            mass = w[mask].sum()
            groups[label] = {
                "mass": float(mass / w.sum()),
                "retained": float(w[mask] @ multiplier[mask] / max(mass, 1e-10)),
                "residual": float(w[mask] @ err[mask] / max(mass, 1e-10)),
            }
        results = {m: stored["metrics"][m] for m in ("base", "partial")}
        for label, mask in (
            ("behind", behind),
            ("ahead", ahead),
            ("either", ~consistent),
        ):
            # Same total weight as soft attenuation, with a weak floor for holes.
            f = np.where(mask, 0.02, 1.0)
            factor = np.ones(len(cloud), "f")
            factor[keep] = f * ((w @ multiplier) / (w @ f))
            image, _ = locked.draw(cloud, o, r, src, target, [], gain=factor)
            results[label] = v.metrics(item["rgb"][t], image)
        frames.append({"view": j, "diagnostic": groups, "scores": results})
    return {"id": record["id"], "frames": frames}


def main(resume):
    cv2.setNumThreads(1)
    rows = []
    for shard, digest in DIGESTS.items():
        assert source.get("test", shard) == digest
        for i, item in enumerate(source.scenes("test", shard)):
            path = CACHE / f"{shard}_{i:02d}.json"
            dest = CACHE / f"oracle_{shard}_{i:02d}.json"
            if not path.exists():
                if resume:
                    continue
                raise FileNotFoundError(path)
            if not (resume and dest.exists()):
                row = evaluate(json.loads(path.read_text()), item)
                dest.write_text(json.dumps(row, allow_nan=False))
            rows.append(json.loads(dest.read_text()))
    if len(rows) != 31:
        print(len(rows), "of 31 complete")
        return
    keys = rows[0]["frames"][0]
    groups = {
        s: {
            k: float(
                np.mean([f["diagnostic"][s][k] for a in rows for f in a["frames"]])
            )
            for k in z
        }
        for s, z in keys["diagnostic"].items()
    }
    summary = {}
    for m in keys["scores"]:
        summary[m] = {}
        for k in ("mae", "ssim", "center_mae"):

            def values(rule, k=k):
                return np.array(
                    [np.mean([f["scores"][rule][k] for f in a["frames"]]) for a in rows]
                )

            data = values(m)
            summary[m][k] = {
                "mean": float(data.mean()),
                "minus_base": paired(data - values("base")),
            }
    print(groups, summary)
    DEST.write_text(
        json.dumps(
            {"groups": groups, "summary": summary, "scenes": rows},
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    main(p.parse_args().resume)
