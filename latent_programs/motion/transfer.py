"""Evaluate persistent edits by measuring their rendered footprint on new views."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import probes, view3d
from .pilot import interval
from .program import Command, Scene


def footprint(base, edited, target):
    change = np.abs(base.astype(float) - edited).sum(2)
    # Ignore single-level RGB rounding and require a visible 8-level peak.
    if change.max() < 8:
        return {"error": 128.0, "xy": None, "fraction": 0.0}
    weights = change / change.sum()
    xy = (weights[..., None] * view3d.PIXELS).sum((0, 1))
    fraction = weights[np.linalg.norm(view3d.PIXELS - target, axis=-1) <= 8].sum()
    return {
        "error": float(np.linalg.norm(xy - target)),
        "xy": xy.tolist(),
        "fraction": float(fraction),
    }


def run(data, i, fresh=False):
    seq = str(data["ids"][i])
    cameras = [view3d.camera(data, i, j) for j in view3d.SOURCE]
    targets = [view3d.camera(data, i, j) for j in view3d.TARGET]
    clouds, origin, radius = view3d.reconstruct(
        data["rgb"][i, list(view3d.SOURCE)], cameras
    )
    queries = probes.clicks(probes.read(seq), cameras[0], targets, radius)
    rows = []
    panel = []
    methods = (
        ("flat", "stereo", "tree") if fresh else ("flat", "stereo", "flat_confidence")
    )
    metrics = {}
    for method in methods:
        scene = Scene(clouds["stereo" if method == "tree" else method])

        def draw(cloud, cameras=cameras, origin=origin, radius=radius, targets=targets):
            return [
                view3d.render(cloud, origin, radius, cameras, cam)[0] for cam in targets
            ]

        base = draw(scene.base)
        if fresh:
            metrics[method] = [
                view3d.metrics(data["rgb"][i, j], pred)
                for j, pred in zip(view3d.TARGET, base, strict=True)
            ]
            if method == "stereo":
                metrics["stereo_uniform"] = [
                    view3d.metrics(data["rgb"][i, j], pred)
                    for j, pred in zip(
                        view3d.TARGET, draw(clouds["stereo_uniform"]), strict=True
                    )
                ]
                np.savez_compressed(
                    probes.ROOT / (seq + ".npz"),
                    cloud=scene.base,
                    origin=origin,
                    radius=radius,
                )
        for k, (click, truth, vis) in enumerate(queries):
            path, anchor, xyz = scene.pick(origin, radius, cameras[0], click)
            if fresh and method != "tree":
                path = f"@{anchor}/{len(scene.select(path))}"
            command = Command(path, (20, -18, 6))
            edited = draw(scene.execute([command]))
            if method == "stereo" and k == 0:
                # Reuse this exact subtree and draw the starting scene as well.
                panel.append((data["rgb"][i, 0], click, None))
            for j in np.flatnonzero(vis):
                uv, _ = targets[j].project(xyz)
                change = footprint(base[j], edited[j], truth[j])
                rows.append(
                    {
                        "method": method,
                        "query": k,
                        "source": click.tolist(),
                        "view": view3d.TARGET[j],
                        "path": path,
                        "anchor": anchor,
                        "size": len(scene.select(path)),
                        "target": truth[j].tolist(),
                        "anchor_error": float(np.linalg.norm(uv - truth[j])),
                        "stationary": float(np.linalg.norm(truth[j] - click)),
                        **change,
                    }
                )
                if method == "stereo" and k == 0 and len(panel) < 5:
                    panel.extend(
                        [(base[j], truth[j], view3d.TARGET[j]), (edited[j], None, None)]
                    )
    if not rows:
        return {"id": seq, "metrics": metrics, "rows": []}, []
    stats = {}
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        stats[method] = {
            metric: float(np.mean([r[metric] for r in subset]))
            for metric in ("stationary", "error", "anchor_error", "fraction")
        }
        stats[method]["missing"] = sum(r["xy"] is None for r in subset)
    return {
        "id": seq,
        "count": len(queries),
        "stats": stats,
        "rows": rows,
        **({"metrics": metrics} if fresh else {}),
    }, panel


def sheet(panels, stem):
    image = Image.new("RGB", (1196, 188 + 196 * len(panels)), "#f4f4ef")
    pen = ImageDraw.Draw(image)

    def label(x, y, text, size=17):
        pen.text(
            (x, y),
            text,
            font=ImageFont.truetype("DejaVuSans.ttf", size),
            fill="#182731",
        )

    label(25, 16, "One 3D edit, two new camera views", 34)
    label(
        25,
        72,
        "Gold marks the requested point. The same group of 3D samples was tinted in both renders.",
        20,
    )
    for i, name in enumerate(
        ("Source click", "Target A", "Edited A", "Target B", "Edited B")
    ):
        label(185 + 198 * i, 121, name, 19)
    for row, (name, panels_) in enumerate(panels):
        y = 156 + row * 196
        label(16, y + 57, name.replace("_", "\n"))
        for j, (im, pos, target) in enumerate(panels_):
            x = 185 + 198 * j
            image.paste(Image.fromarray(im).resize((188, 188)), (x, y))
            if pos is not None:
                a, b = pos * 188 / 128 + [x, y]
                pen.ellipse((a - 6, b - 6, a + 6, b + 6), outline="#182731", width=4)
                pen.ellipse((a - 5, b - 5, a + 5, b + 5), outline="#ffdc37", width=2)
            if target is not None:
                pen.rectangle((x, y, x + 37, y + 23), fill="#f4f4ef")
                label(x, y, f"v{target}")
    image.save(probes.ROOT / (stem + ".png"))


def main(fresh=False):
    stem = "transfer_fresh" if fresh else "transfer"
    cv2.setNumThreads(1)
    with np.load(probes.ROOT / ("fresh.npz" if fresh else "real.npz")) as f:
        data = dict(f)
    probes.fetch(data["ids"])
    results = []
    panels = []
    for i, name in enumerate(data["classes"]):
        result, panel = run(data, i, fresh)
        print(name, result.get("stats"), flush=True)
        results.append(result)
        if panel:
            panels.append((str(name), panel))
    valid = [r["stats"] for r in results if r["rows"]]
    means = {
        m: {k: float(np.mean([r[m][k] for r in valid])) for k in valid[0][m]}
        for m in valid[0]
    }
    controls = {
        m: [r[m]["error"] for r in valid]
        for m in ("flat", "tree" if fresh else "flat_confidence")
    }
    controls["stationary"] = [r["stereo"]["stationary"] for r in valid]
    ci = {
        m: interval(np.array(err) - [r["stereo"]["error"] for r in valid])
        for m, err in controls.items()
    }
    passed = all(
        ci[m][0] > 0 and means["stereo"]["error"] <= 0.9 * np.mean(err)
        for m, err in controls.items()
    )
    summary = {
        "sequences": len(valid),
        "means": means,
        "gain_ci": ci,
        "advance": bool(passed),
    }
    if fresh:
        summary["image_means"] = {
            method: {
                k: float(
                    np.mean(
                        [r[k] for scene in results for r in scene["metrics"][method]]
                    )
                )
                for k in ("mae", "center_mae", "ssim", "psnr")
            }
            for method in ("stereo", "stereo_uniform", "flat")
        }
    print(summary)
    Path(f"run/motion_{stem}.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, allow_nan=False)
        + "\n"
    )
    sheet(panels, stem)


if __name__ == "__main__":
    main("--fresh" in sys.argv[1:])
