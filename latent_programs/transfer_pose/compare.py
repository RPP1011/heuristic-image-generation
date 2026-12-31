"""RGB readout and canonical rendering of interventions. Simulator labels score only."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from motion.front import draw
from tree.evaluate import appearance, average, iou, point_target, project
from tree.fit import ROOT as TREE
from tree.probe import select

from .commands import at, override, readings
from .read import DEV, HELD, ROOT, Decoder


def change(before, after):
    x, a = before
    y, b = after
    return (a ^ b) | (a & b & (np.abs(x.astype(float) - y).max(2) >= 32))


def measure(ref0, ref1, unmodified, render):
    desired = change(ref0, ref1)
    changed = change(unmodified, render)
    support = ref0[1] | ref1[1]
    return {
        "rgb": float(np.abs(render[0].astype(float) - ref1[0])[support].mean()),
        "silhouette": iou(render[1], ref1[1]),
        "change": iou(changed, desired),
        "excess": int((changed & ~desired).sum()),
        "missed": int((desired & ~changed).sum()),
    }


def summarize(rows):
    return {k: average([r[k] for r in rows]) for k in rows[0]}


def assess(name):
    m, _ = select(name)
    enc, f = appearance(name, m)
    programs = {"tree": Decoder(m, limit=0), "add": Decoder(m, "add", limit=0)}
    states = {mode: readings(name, mode) for mode in programs}
    with np.load(TREE / f"{name}_eval.npz") as calibration:
        links = calibration["links"][tuple(m["indices"])]
        owns = calibration["owners"][:, links]
    with (
        np.load(ROOT / f"{name}_eval.npz") as obs,
        np.load(ROOT / f"{name}_targets.npz") as targets,
    ):
        observed = {k: obs[k] for k in ("cameras", "images", "query")}
        test = dict(targets)
    cases = []
    for ti, t in enumerate([10, 12]):
        cams = [project(p, f) for p in observed["cameras"][6 * ti : 6 * ti + 3]]
        original = {key: at(value, t) for key, value in states.items()}
        base_xyz = {
            key: dec.forward(original[key] / 255.0) for key, dec in programs.items()
        }
        base = {
            key: [draw(pts, enc, cam) for cam in cams] for key, pts in base_xyz.items()
        }
        mixed = [
            draw(programs["add"].forward(original["tree"] / 255.0), enc, cam)
            for cam in cams
        ]
        for i, byte in enumerate(test["requested"]):
            letter = chr(i + 65)
            post = {k: override(q, {letter: int(byte)}) for k, q in original.items()}
            xyz = {key: dec.forward(post[key] / 255.0) for key, dec in programs.items()}
            xyz["hold"] = base_xyz["tree"]
            xyz["same_codes_add"] = programs["add"].forward(post["tree"] / 255.0)
            truth = point_target(m["points"][:, :3], links, test["transforms"][ti, i])
            scores = {}
            for key, points in xyz.items():
                steps = []
                for j, cam in enumerate(cams):
                    old = (
                        mixed[j]
                        if key == "same_codes_add"
                        else base["tree" if key == "hold" else key][j]
                    )
                    new = draw(points, enc, cam) if key != "hold" else old
                    raw = observed["images"][6 * ti + j]
                    fg = observed["query"][6 * ti + j] >= 0
                    target = test["images"][ti, i, j]
                    mask = test["masks"][ti, i, j]
                    before = (np.where(fg[:, :, None], raw, 232), fg)
                    after = (np.where(mask[:, :, None], target, 232), mask)
                    steps.append(measure(before, after, old, new))
                    if key != "same_codes_add":
                        stem = ROOT / f"{name}_{t}_{i}_{j}"
                        Image.fromarray(new[0]).save(f"{stem}_{key}.png")
                        if key == "tree":
                            Image.fromarray(after[0]).save(f"{stem}_truth.png")
                            Image.fromarray(before[0]).save(f"{stem}_initial.png")
                scores[key] = summarize(steps)
                scores[key]["mm"] = float(
                    1000 * np.linalg.norm(points - truth, axis=1)[owns[i]].mean()
                )
            cases.append(
                {
                    "frame": t,
                    "control": letter,
                    "value": int(byte),
                    "before": original["tree"].tolist(),
                    "after": post["tree"].tolist(),
                    "scores": scores,
                }
            )
    means = {
        str(t): {
            key: summarize([r["scores"][key] for r in cases if r["frame"] == t])
            for key in scores
        }
        for t in (10, 12)
    }
    print(name, means["10"]["tree"], flush=True)
    return {
        "name": name,
        "parents": m["parent"].tolist(),
        "cases": cases,
        "means": means,
    }


def aggregate(rows):
    out = {}
    samples = np.random.default_rng(159).integers(len(rows), size=(10000, len(rows)))
    for t in ("10", "12"):
        out[t] = {}
        for key in rows[0]["means"][t]:
            info = {}
            for metric in rows[0]["means"][t][key]:
                values = np.array([r["means"][t][key][metric] for r in rows])
                actual = np.array([r["means"][t]["tree"][metric] for r in rows])
                gain = (actual - values) * (
                    1 if metric in ("change", "silhouette") else -1
                )
                info[metric] = {
                    "mean": float(values.mean()),
                    "tree_wins": int((gain > 0).sum()),
                    "gain": float(gain.mean()),
                    "interval": np.quantile(
                        gain[samples].mean(1), [0.025, 0.975]
                    ).tolist(),
                }
            out[t][key] = info
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(assess, DEV + HELD))
    Path("run/pose_interventions.json").write_text(
        json.dumps(
            {"held": aggregate(rows[len(DEV) :]), "robots": rows},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
