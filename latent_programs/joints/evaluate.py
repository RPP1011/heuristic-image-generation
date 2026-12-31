"""Score the discovered program after freezing all camera and command inputs."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from motion.pilot import interval

from .data import DEV, FRESH, ROOT, Q, frames
from .draw import camera, draw, encode, transform
from .observe import capture
from .score import surface, truth


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def pictures(name, paths, enc):
    records = []
    sample = None
    for im, p, f, _ in frames(name, "end", "test", Q):
        cam = camera(p, f, len(im))
        # All predictions made before consulting the held-out image.
        predicted = {k: draw(x, enc, cam) for k, x in paths.items()}
        ref = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
        fg = ref[..., 3] >= 128
        rgb = ref[..., 2::-1].copy()
        rgb[~fg] = 232
        row = {}
        for k, (image, mask) in predicted.items():
            row[k + "_mae"] = float(np.abs(image.astype(float) - rgb)[fg].mean())
            row[k + "_silhouette"] = iou(mask, fg)
        records.append(row)
        if sample is None:
            sample = [predicted[k][0] for k in ("still", "slide", "joint")] + [rgb]
    return {k: float(np.mean([r[k] for r in records])) for k in records[0]}, sample


def evaluate(name):
    r, t = truth(name)
    targets = [cKDTree(surface(name, "start", kind)) for kind in ("dynamic", "static")]
    results = {}
    for n in (12, 8, 4, 2):
        fit = np.load(f"run/joint_{name}_{n}.npz")
        points, maps = capture(name, "start", n, color=n == 12)
        x = points[:, :3]
        if hashlib.sha256(
            np.rint(x * 10000).astype("<i4").tobytes()
        ).hexdigest() != str(fit["digest"]):
            raise ValueError(f"inconsistent input order {name}")
        active = np.unpackbits(fit["active"])[: len(x)].astype(bool)
        seed = np.unpackbits(fit["seed"])[: len(x)].astype(bool)
        paths = {
            "still": x,
            "slide": transform(x, active, fit["slide"]),
            "joint": transform(x, active, fit["code"]),
        }
        # Determine part membership via the closer sampled reference mesh.
        d = [tree.query(x, distance_upper_bound=0.045)[0] for tree in targets]
        reliable = np.minimum(*d) < 0.045
        actual = (d[0] < d[1]) & reliable
        expected = x @ r.T + t
        static = ~actual & reliable
        rec = {
            "points": len(x),
            "matched": int(reliable.sum()),
            "dynamic": int(actual.sum()),
            "chosen": int(fit["choice"]),
            "code": fit["code"].tolist(),
            "ref_angle": float(Rotation.from_matrix(r).magnitude() * 180 / np.pi),
            "angle_error": float(
                Rotation.from_matrix(
                    Rotation.from_rotvec(fit["code"][:3] / 10, degrees=True).as_matrix()
                    @ r.T
                ).magnitude()
                * 180
                / np.pi
            ),
            "seed_iou": iou(seed & reliable, actual),
            "active_iou": iou(active & reliable, actual),
            "leakage": float(np.mean(active[static])) if static.any() else None,
        }
        for k, v in paths.items():
            rec[k] = (
                float(np.linalg.norm((v - expected)[actual], axis=1).mean())
                if actual.any()
                else None
            )
        results[str(n)] = rec
        if n == 12:
            enc = encode(points, maps)
            metrics, panel = pictures(name, paths, enc)
            rec.update(metrics)
            # Show the active labels, and a half-angle interpolation in that camera.
            _, pose, f, _ = next(frames(name, "end", "test", 1))
            query = camera(pose, f, 800)
            marked = points.copy()
            marked[active, 3:6] = [255, 30, 142]
            panel.insert(1, draw(x, encode(marked, maps), query)[0])
            panel.insert(3, draw(transform(x, active, fit["code"], 0.5), enc, query)[0])
    return results, panel


def summary(data):
    summary = {}
    for n in ("12", "8", "4", "2"):
        subset = [data[s][n] for s in FRESH if data[s][n]["dynamic"]]
        keys = ["active_iou", "angle_error", "still", "slide", "joint", "leakage"]
        if n == "12":
            keys.extend(
                [
                    m + suffix
                    for m in ("still", "slide", "joint")
                    for suffix in ("_mae", "_silhouette")
                ]
            )
        means = {
            k: float(np.mean([s[k] for s in subset if s[k] is not None])) for k in keys
        }
        ci = {
            k: interval([s[k] - s["joint"] for s in subset]) for k in ("still", "slide")
        }
        passed = all(ci[k][0] > 0 and means["joint"] <= 0.8 * means[k] for k in ci)
        summary[n] = {
            "objects": len(subset),
            "mean": means,
            "gain_ci": ci,
            "passed": bool(passed),
        }
    return summary


def sheet(panels):
    page = Image.new("RGB", (1280, 160 + 181 * len(panels)), "#f6f5ef")
    ink = ImageDraw.Draw(page)

    def write(x, y, s, size):
        ink.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", size), fill="#192b31"
        )

    write(25, 16, "Moving a discovered part into a new pose", 33)
    write(
        25,
        68,
        "Each row uses one held-out camera. Pink identifies the inferred moving samples. The last column is reference only.",
        18,
    )
    for i, label in enumerate(
        ("Rest", "Part", "Slide only", "Halfway", "Fitted pose", "Reference")
    ):
        write(175 + 182 * i, 110, label, 19)
    for j, (name, panel) in enumerate(panels.items()):
        y = 148 + j * 181
        write(18, y + 55, name.split("_")[0], 19)
        write(18, y + 87, "dev" if name in DEV else "held out", 14)
        for i, im in enumerate(panel):
            page.paste(Image.fromarray(im).resize((173, 173)), (175 + 182 * i, y))
    page.save(ROOT / "joints.png")


def main():
    cv2.setNumThreads(1)
    data, panels = {}, {}
    for name in DEV + FRESH:
        data[name], panels[name] = evaluate(name)
        print(name, data[name]["12"], flush=True)
    measures = summary(data)
    print(measures)
    Path("run/joint_results.json").write_text(
        json.dumps({"summary": measures, "objects": data}, indent=2, allow_nan=False)
        + "\n"
    )
    sheet(panels)


if __name__ == "__main__":
    main()
