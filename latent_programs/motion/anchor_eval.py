"""Separate placement, visibility and image quality on the same scene codes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import anchor, locked, probes, ray_match, resolve, short_arc
from . import view3d as v
from .program import Command, Scene
from .transfer import footprint

OUT = Path("run/motion_anchor.json")
CACHE = v.ROOT / "anchor"
TINT = (20, -18, 6)


def commands(scene, origin, radius, cams, images, clip, click):
    """No target cameras, labels, probe clouds or target images enter here."""
    cam = cams[0]
    _, a, _ = scene.pick(origin, radius, cam, click)
    z = (origin - cam.center) @ cam.rotation[:, 2]
    plane = cam.center + z * cam.rays(click)
    vote, stats = anchor.vote(scene.base, origin, radius, cam, click)
    median, _ = anchor.vote(scene.base, origin, radius, cam, click, quantile=0.5)
    patch, detail = ray_match.locate(images, cams, origin, radius, click)
    rgb, arc, indices = clip
    corrected, track = short_arc.refine(
        short_arc.follow(rgb, click), arc, origin, radius, patch
    )
    track["frames"] = indices[: track["length"]].tolist()
    paths = {
        "nearest": f"@{a}/64",
        "plane": anchor.center(plane, origin, radius),
        "median": median,
        "front": vote,
        "patch": anchor.center(patch, origin, radius),
        "temporal": anchor.center(corrected, origin, radius),
    }
    return {
        "click": click.tolist(),
        "paths": paths,
        "front": stats,
        "patch": detail,
        "motion": track,
    }


def summarize(rows):
    return {
        k: {m: float(np.mean([r[k][m] for r in rows])) for m in val}
        for k, val in rows[0].items()
    }


def compare(scenes, a, b, key, group="metrics"):
    # Positive means a beats b.
    sign = 1 if key in ("fraction", "ssim", "psnr") else -1
    delta = sign * np.array([s[group][a][key] - s[group][b][key] for s in scenes])
    samples = np.random.default_rng(412).choice(delta, (10000, len(delta))).mean(1)
    return {
        "gain": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def location(path, cloud, origin, radius):
    coord = (
        anchor.unpack(path)[0]
        if path.startswith("!")
        else cloud[int(path[1:].split("/")[0]), :3]
    )
    return origin + (coord.astype("f") - 127.5) * (radius / 128)


def result(base, edit, uv, truth):
    change = footprint(base, edit, truth)
    return {
        "anchor": float(np.linalg.norm(uv - truth)),
        "error": change["error"],
        "fraction": change["fraction"],
        "missing": int(change["xy"] is None),
        "peak": int(np.abs(base.astype(int) - edit).sum(2).max()),
    }


def subject(job):
    split, i = job
    cv2.setNumThreads(1)
    with np.load(v.ROOT / (split + ".npz")) as f:
        d = dict(f)
    seq = str(d["ids"][i])
    cams = [v.camera(d, i, j) for j in v.SOURCE]
    images = d["rgb"][i, list(v.SOURCE)]
    targets = [v.camera(d, i, j) for j in v.TARGET]
    clouds, origin, radius = v.reconstruct(images, cams)
    cloud = clouds["stereo"]
    scene = Scene(cloud)
    clip = short_arc.read(seq, *d["frame_numbers"][i, :2])
    np.testing.assert_array_equal(clip[2][[0, -1]], d["frame_indices"][i, :2])
    np.testing.assert_array_equal(clip[0][[0, -1]], images[:2])
    probes_in = probes.clicks(probes.read(seq), cams[0], targets, radius)
    traces = [
        commands(scene, origin, radius, cams, images, clip, q[0]) for q in probes_in
    ]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE / (seq + ".npz"), cloud=cloud, origin=origin, radius=radius
    )
    rows = []
    stills = []
    for j, target in enumerate(targets):
        queries = [k for k, q in enumerate(probes_in) if q[2][j]]
        paths = list(
            dict.fromkeys(path for k in queries for path in traces[k]["paths"].values())
        )
        base, edits = locked.draw(
            cloud,
            origin,
            radius,
            cams,
            target,
            [scene.select(path) for path in paths],
            TINT,
        )
        np.testing.assert_array_equal(
            base, resolve.render(cloud, origin, radius, cams, target)[0]
        )
        edits = dict(zip(paths, edits, strict=True))
        original = v.render(cloud, origin, radius, cams, target)[0]
        ref = d["rgb"][i, v.TARGET[j]]
        stills.append(
            {"original": v.metrics(ref, original), "resolve": v.metrics(ref, base)}
        )
        for k in queries:
            truth = probes_in[k][1][j]
            metrics = {}
            for key, path in traces[k]["paths"].items():
                xyz = location(path, cloud, origin, radius)
                uv = target.project(xyz)[0]
                metrics[key] = result(base, edits[path], uv, truth)
                if key in ("patch", "nearest"):
                    changed = scene.execute([Command(path, TINT)])
                    metrics[key + "_dynamic"] = result(
                        base,
                        resolve.render(changed, origin, radius, cams, target)[0],
                        uv,
                        truth,
                    )
                    metrics[key + "_original"] = result(
                        original,
                        v.render(changed, origin, radius, cams, target)[0],
                        uv,
                        truth,
                    )
            rows.append(
                {
                    "query": k,
                    "view": v.TARGET[j],
                    "target": truth.tolist(),
                    "scores": metrics,
                }
            )
    report = {
        "id": seq,
        "sha256": str(d["sha256"][i]),
        "cloud_sha256": hashlib.sha256(cloud.tobytes()).hexdigest(),
        "class": str(d["classes"][i]),
        "traces": traces,
        "rows": rows,
        "stills": stills,
        "images": summarize(stills),
        "metrics": summarize([row["scores"] for row in rows]) if rows else {},
    }
    print(
        seq,
        len(rows),
        {k: round(val["error"], 2) for k, val in report["metrics"].items()},
        flush=True,
    )
    return report


def main(split):
    with ProcessPoolExecutor(3) as pool:
        reports = list(pool.map(subject, [(split, i) for i in range(8)]))
    scenes = [s for s in reports if s["rows"]]
    edit_means = summarize([s["metrics"] for s in scenes])
    pairs = [
        ("patch", m)
        for m in (
            "nearest",
            "plane",
            "median",
            "front",
            "patch_dynamic",
            "nearest_original",
        )
    ] + [
        ("temporal", "patch"),
        ("front", "median"),
        ("nearest", "nearest_dynamic"),
        ("patch_original", "nearest_original"),
    ]
    comparisons = {
        a + "_vs_" + b: {
            k: compare(scenes, a, b, k)
            for k in ("anchor", "error", "fraction", "missing")
        }
        for a, b in pairs
    }
    images = summarize([s["images"] for s in reports])
    changes = {
        k: compare(reports, "resolve", "original", k, "images")
        for k in images["original"]
    }
    out = {
        "summary": {
            "eligible": len(scenes),
            "means": edit_means,
            "comparisons": comparisons,
            "images": images,
            "image_change": changes,
        },
        "scenes": reports,
    }
    dest = OUT if split == "unseen" else CACHE / (split + ".json")
    dest.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(edit_means, images)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("real", "fresh", "unseen"), default="real")
    main(p.parse_args().split)
