"""Subpixel support and front-weighted color for dense articulated point clouds."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def draw(xyz, encoding, cam):
    """Project the exact six-byte representation used by joints.draw.draw.

    Only the per-frame readout changes. Silhouette and visibility weights
    depend on geometry, source and confidence, never on the edited RGB.
    """
    origin, radius, cameras, features = encoding
    coords = np.rint((xyz - origin) * 128 / radius + 127.5)
    keep = ((coords >= 0) & (coords < 256)).all(1)
    cloud = np.column_stack((coords, features))[keep].astype(np.uint8)
    uv, z = cam.project(origin + (cloud[:, :3].astype(float) - 127.5) * (radius / 128))
    inside = (z > 0) & (uv > -1).all(1) & (uv < 128).all(1)
    uv, z, cloud = uv[inside], z[inside], cloud[inside]

    # Only the four adjacent pixel centers can lie within one pixel.
    corners = np.floor(uv).astype(int)[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]
    dist2 = ((corners - uv[:, None]) ** 2).sum(2)
    src, which = np.nonzero(
        (dist2 < 1) & (corners >= 0).all(2) & (corners < 128).all(2)
    )
    image = np.full((128, 128, 3), 232, dtype=np.uint8)
    if not len(src):
        return image, np.zeros((128, 128), bool)
    pixel = corners[src, which] @ [1, 128]
    d2 = dist2[src, which]

    def accum(weights=None):
        return np.bincount(pixel, weights, minlength=128**2).reshape(128, 128)

    # Adapt the minimum support to local sampling density. Cap it so a
    # heavily oversampled foreground cannot erase a neighboring thin limb.
    density = cv2.blur(accum().astype(float), (3, 3)) / np.pi
    evidence = accum(np.exp(-d2 / (2 * 0.20**2)))
    mask = evidence >= np.clip(0.09 * density, 0.13, 1.30)
    # Close small interior gaps only when there is some real local support.
    neighbors = cv2.boxFilter(mask.astype(np.uint8), -1, (3, 3), normalize=False)
    mask |= (neighbors >= 6) & (evidence > 0)

    # A soft depth buffer. One e-fold per five position bins tolerates
    # quantization and grazing surfaces, favoring the nearest visible layer.
    centers = np.stack([c.center for c in cameras])
    separation = np.linalg.norm(centers - cam.center, axis=1)
    source = cloud[:, 5] >> 5
    confidence = (cloud[:, 5] & 31).astype(float) / 31
    proximity = separation[source] / max(separation.mean(), 1e-8)
    weight = np.exp(
        -d2 / (2 * 0.22**2)
        - (z[src] - z.min()) * 128 / (5 * radius)
        - 3 * proximity[src]
    ) * (0.15 + confidence[src] ** 2)
    packed = cloud[:, 3].astype(int) * 256 + cloud[:, 4]
    normalizer = accum(weight)[mask]
    for channel, shift in enumerate((10, 5, 0)):
        color = ((packed >> shift) & 31) * (255 / 31)
        values = accum(weight * color[src])[mask] / normalizer
        image[:, :, channel][mask] = np.rint(values.clip(0, 255))
    return image, mask


def evaluate(name):
    """Read only original frozen trees. Use tree.evaluate's image protocol."""
    from joints.draw import draw as baseline
    from tree.evaluate import ROOT, appearance, average, iou, mark, project, summaries
    from tree.program import edit

    with np.load(ROOT / f"{name}.npz") as source:
        model = dict(source)
    with np.load(f"run/tree_{name}_fit.npz") as original:
        for key in ("parent", "codes", "masks", "digest"):
            np.testing.assert_array_equal(model[key], original[key])
    enc, focal = appearance(name, model)
    variants = [mark(enc, m) for m in model["masks"]]
    with np.load(ROOT / f"{name}_eval.npz") as data:
        q = dict(data)
    views = {"original": [], "front": []}
    for a, action in enumerate(q["actions"]):
        xyz = edit(model, action)
        for j in range(3 * a, 3 * a + 3):
            cam = project(q["cameras"][j], focal)
            ref = q["query_links"][j]
            fg = ref >= 0
            truth = fg & q["owners"][:, ref.clip(min=0)]
            for method, renderer in (("original", baseline), ("front", draw)):
                image, mask = renderer(xyz, enc, cam)
                marks, spill = [], []
                for variant, target in zip(variants, truth, strict=True):
                    tint, _ = renderer(xyz, variant, cam)
                    change = (np.abs(image.astype(float) - tint).max(2) >= 32) & mask
                    marks.append(iou(change, target))
                    spill.append(float(np.count_nonzero(change & ~target)))
                views[method].append(
                    {
                        "rgb": float(
                            np.abs(image[fg].astype(float) - q["images"][j][fg]).mean()
                        ),
                        "silhouette": iou(mask, fg),
                        "edit": average(marks),
                        "false_edit_pixels": average(spill),
                        "excess_pixels": float(np.count_nonzero(mask & ~fg)),
                        "missed_pixels": float(np.count_nonzero(~mask & fg)),
                    }
                )
    scores = {key: summaries(rows) for key, rows in views.items()}
    print(name, scores, flush=True)
    return {"name": name, "scores": scores, "views": views}


def compare(names):
    from tree.evaluate import summaries

    rows = [evaluate(name) for name in names]
    means = {
        m: summaries([row["scores"][m] for row in rows]) for m in ("original", "front")
    }
    rng = np.random.default_rng(23)
    boot = rng.integers(len(rows), size=(10000, len(rows)))
    gains = {}
    for key in means["front"]:
        sign = 1 if key in ("silhouette", "edit") else -1
        delta = np.array(
            [
                sign * (r["scores"]["front"][key] - r["scores"]["original"][key])
                for r in rows
            ]
        )
        gains[key] = {
            "gain": float(delta.mean()),
            "wins": int((delta > 0).sum()),
            "interval": np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist(),
        }
    return {"means": means, "positive_is_better": gains, "robots": rows}


def main():
    import argparse

    from tree.fit import DEV, HELD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="include six held-out robots and write report",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = {
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "development": compare(DEV),
    }
    if args.confirm:
        report["confirmation"] = compare(HELD)
        print(report["confirmation"]["positive_is_better"])
        Path("run/motion_front.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
