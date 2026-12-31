"""Confidence and visibility-aware interpolation of fixed quantized stereo points."""

import cv2
import numpy as np

from motion import view3d as v


def _splat(xy, values):
    x, y = np.floor(xy).astype(int).T
    pixels = np.zeros((128, 128, values.shape[1]), np.float32)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        weight = (1 - np.abs(x + du - xy[:, 0])) * (1 - np.abs(y + dv - xy[:, 1]))
        np.add.at(pixels, (y + dv, x + du), values * weight[:, None])
    return pixels


def _interpolate(pix, sigma, threshold):
    # Sum normalized local evidence from fine to broad support.
    acc = cv2.GaussianBlur(pix, (0, 0), sigma)
    for s in (2, 4, 8, 16, 32):
        broad = cv2.GaussianBlur(pix, (0, 0), s)
        mix = threshold / (threshold + acc[:, :, -1:])
        acc = acc * (1 - mix) + broad * mix
    return acc[:, :, :-1] / np.maximum(acc[:, :, -1:], 1e-12)


def render(cloud, origin, radius, cameras, target):
    """Resolve a weighted stereo cloud from source centers and a query camera.

    The local depth and color statistics are recomputed in target coordinates.
    They add no bytes to the saved representation.
    """
    pts = origin + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    packed = cloud[:, 3].astype(np.uint16) * 256 + cloud[:, 4]
    colors = np.column_stack([packed >> 10, (packed >> 5) & 31, packed & 31]).astype(
        "f"
    ) * (255 / 31)
    source = cloud[:, 5] >> 5
    confidence = (cloud[:, 5] & 31).astype("f") / 31
    xy, z = target.project(pts)
    keep = (z > 0) & (xy >= 0).all(-1) & (xy < 127).all(-1)
    xy, z, colors = xy[keep], z[keep] / radius, colors[keep]
    if not len(xy):
        raise ValueError("no points project into the query camera")

    # A large translation along an optical ray changes appearance less
    # than the same translation across the ray. Use per-point ray directions.
    def unit(vectors):
        return vectors / np.maximum(
            np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8
        )

    centers = np.stack([c.center for c in cameras])
    distance = np.linalg.norm(centers - target.center, axis=1) / radius
    rays = unit(pts[keep] - target.center)
    observed = unit(pts[keep] - centers[source[keep]])
    chord = np.linalg.norm(rays - observed, axis=1)
    proximity = np.exp(5 * distance.min() - distance[source[keep]] - 4 * chord)
    # Soft front-to-back preference. The nonzero floor keeps uncertain
    # points available where all sources have low confidence.
    weight = proximity * (0.15 + confidence[keep] ** 2) * np.exp(1 - z)

    # First pass estimates a depth distribution and local color at each
    # projected point. Reject unsupported floaters even if they are close.
    first = _splat(
        xy, np.column_stack([colors, z, z * z, np.ones_like(z)]) * weight[:, None]
    )
    smooth = cv2.GaussianBlur(first, (0, 0), 1.6)
    moments = v._sample(smooth, xy[None])[0]
    avg = moments[:, :-1] / np.maximum(moments[:, -1:], 1e-12)
    scale = np.sqrt(0.02**2 + np.maximum(0, avg[:, 4] - avg[:, 3] ** 2))
    dz = (z - avg[:, 3]) / scale
    err = np.abs(colors - avg[:, :3]).mean(1)
    consistency = np.exp(-0.5 * np.minimum(5, dz * dz)) / (1 + 0.5 * (err / 40) ** 2)
    weight *= consistency

    # Second pass splats the resolved points and interpolates sparse areas.
    pix = _splat(xy, np.column_stack([colors, np.ones_like(z)]) * weight[:, None])
    out = _interpolate(pix, 1.35, 0.0002)
    out = cv2.bilateralFilter(out.astype("f"), 7, 60, 2)
    diagnostics = {
        "projected": len(xy),
        "downweighted_by_half": float((consistency < 0.5).mean()),
        "depth_outliers": float((np.abs(dz) > 2).mean()),
        "depth_outliers_behind": float((dz > 2).mean()),
    }
    return np.rint(out.clip(0, 255)).astype(np.uint8), diagnostics


def _means(rows):
    return {
        m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]}
        for m in rows[0]
    }


def _paired(scenes):
    rng = np.random.default_rng(412)
    boot = rng.integers(len(scenes), size=(10000, len(scenes)))
    out = {}
    for baseline in ("stereo", "stereo_uniform"):
        out[baseline] = {}
        for key in ("mae", "center_mae", "ssim", "psnr"):
            sign = 1 if key in ("ssim", "psnr") else -1
            delta = np.array(
                [sign * (s["candidate"][key] - s[baseline][key]) for s in scenes]
            )
            out[baseline][key] = {
                "gain": float(delta.mean()),
                "interval": np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist(),
                "wins": int((delta > 0).sum()),
            }
    return out


def evaluate(data):
    rows = []
    examples = []
    for i, category in enumerate(data["classes"]):
        cams = [v.camera(data, i, j) for j in v.SOURCE]
        clouds, origin, radius = v.reconstruct(data["rgb"][i, list(v.SOURCE)], cams)
        frames = []
        for j in v.TARGET:
            target = v.camera(data, i, j)
            predictions = {
                k: v.render(clouds[k], origin, radius, cams, target)[0]
                for k in ("stereo", "stereo_uniform")
            }
            predictions["candidate"], trace = render(
                clouds["stereo"], origin, radius, cams, target
            )
            reference = data["rgb"][i, j]
            scores = {k: v.metrics(reference, img) for k, img in predictions.items()}
            frames.append({"index": j, "metrics": scores, "diagnostics": trace})
            if j == 5:
                examples.append(
                    (
                        str(category),
                        [
                            predictions[k]
                            for k in ("stereo_uniform", "stereo", "candidate")
                        ]
                        + [reference],
                    )
                )
        mean = _means([f["metrics"] for f in frames])
        rows.append(
            {
                "sequence": str(data["ids"][i]),
                "category": str(category),
                "scores": mean,
                "frames": frames,
            }
        )
        print(category, {m: round(s["mae"], 2) for m, s in mean.items()}, flush=True)
    scores = [row["scores"] for row in rows]
    return {
        "mean": _means(scores),
        "paired": _paired(scores),
        "sequences": rows,
    }, examples


def board(examples):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1350, 1370), "#f4f6f4")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size=15, bold=False, ink="#193330"):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        draw.text((x, y), label, font=font, fill=ink)

    text(18, 10, "Same 3D points, revised rendering", 29, True)
    text(
        18,
        53,
        "View 05 for each sequence. The weighted and revised columns use identical clouds. The uniform control samples a separate cloud.",
        15,
    )
    for block, (label, rows) in enumerate(examples):
        x = 18 + 666 * block
        text(x, 87, label, 19, True, "#076758")
        for k, m in enumerate(["Uniform", "Weighted", "Revised", "Reference"]):
            text(x + 118 + k * 133, 129, m, 15, True)
        for i, (category, frames) in enumerate(rows):
            y = 156 + i * 150
            words = category.split("_")
            for t, word in enumerate(words):
                text(x, y + 53 + (t - (len(words) - 1) / 2) * 17, word, 14, True)
            for k, picture in enumerate(frames):
                image.paste(Image.fromarray(picture), (x + 118 + 133 * k, y))
    image.save(v.ROOT / "resolve.png")


def main():
    import hashlib
    import json
    from pathlib import Path

    cv2.setNumThreads(1)
    source = Path(__file__)
    report = {
        "rule_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source": v.SOURCE,
        "target": v.TARGET,
        "positive_gain": "improvement over each control",
        "bootstrap": "10000 sequence resamples with replacement, seed 412, percentile 95% interval",
    }
    examples = []
    for stage, name in (("development", "real"), ("confirmation", "fresh")):
        with np.load(v.ROOT / (name + ".npz"), allow_pickle=False) as f:
            data = dict(f)
        if stage == "confirmation":
            seen = {s["sequence"] for s in report["development"]["sequences"]}
            if seen.intersection(map(str, data["ids"])):
                raise ValueError("overlapping development and confirmation IDs")
        split, previews = evaluate(data)
        report[stage] = split
        print(stage, split["mean"], flush=True)
        examples.append((stage.capitalize(), previews))
    primary = ("mae", "center_mae", "ssim")
    for stage in ("development", "confirmation"):
        checks = [c[key] for c in report[stage]["paired"].values() for key in primary]
        report[stage]["all_point_gains_positive"] = all(c["gain"] > 0 for c in checks)
        report[stage]["all_lower_bounds_positive"] = all(
            c["interval"][0] > 0 for c in checks
        )
    board(examples)
    Path("run/motion_resolve.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
