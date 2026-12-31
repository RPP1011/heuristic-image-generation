"""Test automated and guided edit localization on the same stereo scenes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import anchor, arc_data, arc_track, locked, probes, support_view, texture_match
from . import view3d as v
from .anchor_eval import TINT, compare, location, result, summarize
from .pair_click import triangulate
from .program import Scene

OUT = Path("run/motion_orbit.json")
CACHE = v.ROOT / "orbit"


def propose(cloud, origin, radius, cams, images, arc, clicks):
    """Infer all one-click addresses and camera choices before any user response."""
    low, high, views, _ = arc
    front = [anchor.vote(cloud, origin, radius, cams[0], click)[0] for click in clicks]
    full = arc_track.estimates(high, views, origin, radius, clicks, front)
    small = arc_track.estimates(low, views, origin, radius, clicks, front, window=11)
    traces = []
    for i, click in enumerate(clicks):
        match, detail = texture_match.locate(cloud, origin, radius, cams, images, click)
        choice, scores = support_view.choose(cloud, origin, radius, cams, images, click)
        viewscores = scores["views"]
        candidates = [s for s in viewscores if s["inside"] and s["sine"] >= 0.12]
        closest = (
            max(candidates, key=lambda s: s["cosine"])["index"] if candidates else 1
        )
        maxangle = max(viewscores, key=lambda s: s["sine"])["index"]
        choices = {"next": 1, "closest": closest, "widest": maxangle, "chosen": choice}
        paths = {
            "front": front[i],
            "texture": match,
            "low": small[i]["pooled"][0],
            **{k: val[0] for k, val in full[i].items()},
        }
        traces.append(
            {
                "click": click.tolist(),
                "paths": paths,
                "choices": choices,
                "cameras": viewscores,
                "texture": detail,
                "tracks": {k: val[1] for k, val in full[i].items()},
                "low": small[i]["pooled"][1],
            }
        )
    return traces


def responses(cams, points, origin, radius, trace, projected):
    """Simulate a response in exactly one chosen camera per guided method."""
    idx = np.linalg.norm(projected[0][0] - trace["click"], axis=1).argmin()
    np.testing.assert_allclose(projected[0][0][idx], trace["click"], atol=1e-4)
    first = np.rint(trace["click"])
    info = {}
    for key, j in trace["choices"].items():
        uv, vis = projected[j]
        rays = points[idx] - np.stack((cams[0].center, cams[j].center))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        sine = float(np.linalg.norm(np.cross(*rays)))
        success = False
        path = trace["paths"]["front"]
        if vis[idx]:
            second = np.rint(uv[idx])
            try:
                path, _ = triangulate(cams[0], cams[j], first, second, origin, radius)
                success = True
            except ValueError:
                pass
        info[key] = {
            "sine": sine,
            "visible": bool(vis[idx]),
            "useful": bool(vis[idx] and sine >= 0.1),
            "wide": bool(vis[idx] and sine >= 0.25),
            "accepted": success,
            "view": v.SOURCE[j],
            "path": path,
            "second": second.tolist() if vis[idx] else None,
        }
    return info


def subject(job):
    split, i = job
    cv2.setNumThreads(1)
    with np.load(v.ROOT / (split + ".npz")) as f:
        data = dict(f)
    seq = str(data["ids"][i])
    cams = [v.camera(data, i, j) for j in v.SOURCE]
    images = data["rgb"][i, list(v.SOURCE)]
    targets = [v.camera(data, i, j) for j in v.TARGET]
    clouds, o, r = v.reconstruct(images, cams)
    scene = Scene(clouds["stereo"])
    arc = arc_data.read(data, i)
    points = probes.read(seq)
    questions = probes.clicks(points, cams[0], targets, r)
    traces = propose(scene.base, o, r, cams, images, arc, [q[0] for q in questions])
    projected = [probes.projection(points, cam, r) for cam in cams]
    for trace in traces:
        trace["responses"] = responses(cams, points, o, r, trace, projected)
        trace["paths"].update({k: t["path"] for k, t in trace["responses"].items()})
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE / (seq + ".npz"), cloud=scene.base, origin=o, radius=r)
    rows = []
    for j, target in enumerate(targets):
        indices = [k for k, q in enumerate(questions) if q[2][j]]
        if not indices:
            continue
        paths = list(
            dict.fromkeys(p for k in indices for p in traces[k]["paths"].values())
        )
        base, edits = locked.draw(
            scene.base, o, r, cams, target, [scene.select(p) for p in paths], TINT
        )
        renders = dict(zip(paths, edits, strict=True))
        for k in indices:
            truth = questions[k][1][j]
            scores = {}
            for method, p in traces[k]["paths"].items():
                uv = target.project(location(p, scene.base, o, r))[0]
                scores[method] = result(base, renders[p], uv, truth)
            rows.append(
                {
                    "query": k,
                    "view": v.TARGET[j],
                    "target": truth.tolist(),
                    "scores": scores,
                }
            )
    metrics = summarize([row["scores"] for row in rows]) if rows else {}
    choices = (
        summarize(
            [
                {
                    k: {m: int(a[m]) for m in ("visible", "useful", "wide", "accepted")}
                    for k, a in t["responses"].items()
                }
                for t in traces
            ]
        )
        if traces
        else {}
    )
    print(
        seq,
        len(rows),
        {k: round(vv["error"], 2) for k, vv in metrics.items()},
        flush=True,
    )
    return {
        "id": seq,
        "sha256": str(data["sha256"][i]),
        "class": str(data["classes"][i]),
        "cloud_sha256": hashlib.sha256(scene.base.tobytes()).hexdigest(),
        "frames": arc[-1].tolist(),
        "metrics": metrics,
        "guidance": choices,
        "traces": traces,
        "rows": rows,
    }


def report(results):
    scenes = [r for r in results if r["rows"]]
    comparisons = {}
    for a, controls in [
        ("pooled", ["front", "single", "median", "low", "texture"]),
        ("texture", ["front"]),
        ("chosen", ["front", "next", "closest", "widest", "pooled"]),
    ]:
        for b in controls:
            comparisons[f"{a}_vs_{b}"] = {
                m: compare(scenes, a, b, m)
                for m in ("anchor", "error", "fraction", "missing")
            }
    # Reverse the sign from the lower-is-better default for binary successes.
    guidance = {}
    for b in ("next", "closest", "widest"):
        guidance[b] = {}
        for key in ("visible", "useful", "wide", "accepted"):
            values = np.array(
                [s["guidance"]["chosen"][key] - s["guidance"][b][key] for s in scenes]
            )
            samples = (
                np.random.default_rng(412).choice(values, (10000, len(values))).mean(1)
            )
            guidance[b][key] = {
                "gain": float(values.mean()),
                "wins": int((values > 0).sum()),
                "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
    return {
        "eligible": len(scenes),
        "means": summarize([r["metrics"] for r in scenes]),
        "comparisons": comparisons,
        "choices": summarize([r["guidance"] for r in scenes]),
        "guidance": guidance,
    }


def main(split):
    count = 12 if split == "orbit" else 8
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(subject, [(split, i) for i in range(count)]))
    summary = report(results)
    print(summary["means"])
    dest = OUT if split == "orbit" else CACHE / (split + ".json")
    dest.write_text(
        json.dumps({"summary": summary, "scenes": results}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("orbit", "real", "fresh", "unseen"), default="real"
    )
    main(p.parse_args().split)
