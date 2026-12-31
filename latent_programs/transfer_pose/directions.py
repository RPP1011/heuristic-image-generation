"""Select redundant or complementary viewing directions without looking at errors."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motion.front import draw
from tree.evaluate import appearance, project
from tree.probe import select

from .commands import override
from .compare import measure, summarize
from .read import HELD, ROOT, Decoder


def choose(poses, groups):
    v = poses[:, :3, 2].astype(float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    information = np.eye(3) - v[:, :, None] * v[:, None, :]
    return max(groups, key=lambda ids: np.linalg.det(information[ids].mean(0)))


def replay(name):
    records = json.loads(Path("run/pose_subsets.json").read_text())["robots"][name]
    with np.load(ROOT / f"{name}_sensor.npz") as stream:
        poses = stream["poses"]
    choices = {}
    for n in [2, 3, 6]:
        ids = choose(poses, [r["views"] for r in records if len(r["views"]) == n])
        choices[n] = next(r for r in records if r["views"] == ids)
    m, _ = select(name)
    enc, f = appearance(name, m)
    dec = Decoder(m, limit=0)
    with (
        np.load(ROOT / f"{name}_eval.npz") as clip,
        np.load(ROOT / f"{name}_targets.npz") as targets,
    ):
        cameras = [project(cam, f) for cam in clip["cameras"][:3]]
        ref0 = clip["images"][:3]
        fg = clip["query"][:3] >= 0
        ref1 = targets["images"][0]
        masks = targets["masks"][0]
        ref0 = np.where(fg[..., None], ref0, 232)
        ref1 = np.where(masks[..., None], ref1, 232)
        requested = targets["requested"]
    out = {}
    for n, r in choices.items():
        before = np.asarray(r["codes"][-1], np.uint8)
        xyz = dec.forward(before / 255.0)
        base = [draw(xyz, enc, cam) for cam in cameras]
        scores = []
        for i, value in enumerate(requested):
            q = override(before, {chr(65 + i): int(value)})
            points = dec.forward(q / 255.0)
            scores.append(
                summarize(
                    [
                        measure(
                            (ref0[j], fg[j]),
                            (ref1[i, j], masks[i, j]),
                            base[j],
                            draw(points, enc, cam),
                        )
                        for j, cam in enumerate(cameras)
                    ]
                )
            )
        out[n] = {
            "views": r["views"],
            "control_mae": r["mae"],
            "codes": r["codes"][-1],
            "current": summarize(scores),
        }
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(HELD, pool.map(replay, HELD), strict=True))
    summary = {
        n: {
            "current": summarize([row[n]["current"] for row in rows.values()]),
            "control_mae": float(
                np.mean([row[n]["control_mae"] for row in rows.values()])
            ),
        }
        for n in [2, 3, 6]
    }
    reference = json.loads(Path("run/pose_interventions.json").read_text())["held"][
        "10"
    ]["tree"]
    for metric, value in summary[6]["current"].items():
        np.testing.assert_allclose(value, reference[metric]["mean"])
    print(summary)
    Path("run/pose_directions.json").write_text(
        json.dumps({"summary": summary, "robots": rows}, indent=2, allow_nan=False)
        + "\n"
    )
