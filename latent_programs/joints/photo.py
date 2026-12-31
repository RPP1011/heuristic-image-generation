"""Calibrated RGB-only moving support discovery, independent of depth experiment."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion

from .data import DEV, FRESH, ROOT, N, Q

W, OUT = 256, 128
SIDE, RES = 2.6, 160
KERNEL = np.ones((3, 3), np.uint8)


def selected(entry, evaluate):
    if entry == "transforms_train.json":
        return True
    if entry.startswith(("start/train/rgba/", "end/train/rgba/")) and entry.endswith(
        ".png"
    ):
        return int(Path(entry).stem) < N
    if not evaluate:
        return False
    if entry.startswith("end/test/rgba/") and entry.endswith(".png"):
        return int(Path(entry).stem) < Q
    return entry in {
        "transforms_test.json",
        "gt/start/start_static_rotate.ply",
        "gt/end/end_dynamic_rotate.ply",
    }


def cameras(name, state, split="train"):
    base = ROOT / name
    info = json.loads((base / f"transforms_{split}.json").read_text())
    poses = {
        Path(f["file_path"]).with_suffix("").as_posix(): np.array(f["transform_matrix"])
        for f in info["frames"]
    }
    f = 0.5 / np.tan(info["camera_angle_x"] / 2)
    for i in range(N if split == "train" else Q):
        key = f"{state}/{split}/rgba/{i:04d}"
        yield (poses[key], f), base / (key + ".png")


def extract(rgb):
    # PARIS uses a constant studio background. Estimate it from each image.
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0).astype(np.int16)
    fg = np.max(np.abs(rgb.astype(np.int16) - bg), axis=2) > 2
    mask = (
        cv2.resize(fg.astype(np.float32), (W, W), interpolation=cv2.INTER_AREA) >= 0.5
    )
    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    return cv2.resize(rgb, (W, W), interpolation=cv2.INTER_AREA), outside


def read(name, state):
    views = []
    for cam, path in cameras(name, state):
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(path)
        views.append((cam, *extract(rgb)))
    return views


def project(xyz, camera, w):
    pose, f = camera
    local = (xyz - pose[:3, 3]) @ pose[:3, :3]
    z = -local[:, 2]
    uv = np.floor(
        local[:, :2] * [w * f, -w * f] / np.maximum(z[:, None], 1e-6) + w / 2
    ).astype(np.int64)
    x, y = uv.T
    valid = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < w)
    return x.clip(0, w - 1), y.clip(0, w - 1), z, valid


def hull(views):
    """Coarse-to-fine silhouette intersection; return only the exterior shell."""
    offsets = np.indices((2,) * 3).reshape(3, -1).T
    for n in (RES // 4, RES // 2, RES):
        if n == RES // 4:
            cells = np.indices((n,) * 3).reshape(3, -1).T
        else:
            cells = (cells[:, None, :] * 2 + offsets).reshape(-1, 3)
        xyz = ((cells + 0.5) / n - 0.5) * SIDE
        seen = np.zeros(len(xyz), int)
        kept = np.ones(len(xyz), bool)
        for cam, _, outside in views:
            x, y, z, valid = project(xyz, cam, W)
            seen += valid
            margin = (
                1.1 if n == RES else 1.1 + W * cam[1] * SIDE / n / np.maximum(z, 1e-6)
            )
            kept &= (~valid) | (outside[y, x] <= margin)
        cells = cells[kept & (seen >= len(views) // 2)]
    occupied = np.zeros((RES,) * 3, bool)
    occupied[tuple(cells.T)] = True
    shell = occupied & ~binary_erosion(occupied)
    return ((np.argwhere(shell) + 0.5) / RES - 0.5) * SIDE


def buffer(xyz, cam, w):
    x, y, z, valid = project(xyz, cam, w)
    depth = np.full((w, w), np.inf)
    np.minimum.at(depth, (y[valid], x[valid]), z[valid])
    return depth


def evidence(points, shell, views):
    """Contradiction count and mean visible color, using only inferred geometry."""
    votes = np.zeros(len(points), int)
    color = np.zeros((len(points), 3))
    count = np.zeros(len(points), int)
    for cam, img, outside in views:
        x, y, z, valid = project(points, cam, W)
        votes += valid & (outside[y, x] > 3)
        front = cv2.erode(buffer(shell, cam, W), KERNEL)[y, x]
        seen = valid & (outside[y, x] == 0) & (np.abs(front - z) < 2 * SIDE / RES)
        color[seen] += img[y[seen], x[seen]]
        count += seen
    return votes, color / np.maximum(count[:, None], 1), count


def render(xyz, cam, flags):
    x, y, z, valid = project(xyz, cam, OUT)
    depth = buffer(xyz, cam, OUT)
    top = valid & (z == depth[y, x])
    support = np.isfinite(depth)
    filled = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL) > 0
    results = {}
    for key, flag in flags.items():
        keep = top & flag
        mask = np.zeros_like(depth, np.uint8)
        mask[y[keep], x[keep]] = 1
        results[key] = (mask > 0) | (filled & ~support & (cv2.dilate(mask, KERNEL) > 0))
    return filled, results


def nearest(views, cam):
    return min(views, key=lambda v: np.linalg.norm(v[0][0][:3, 3] - cam[0][:3, 3]))


def infer(start, end, queries):
    a, b = hull(start), hull(end)
    votes, ca, na = evidence(b, a, start)
    _, cb, nb = evidence(b, b, end)
    different = (na >= 2) & (nb >= 2) & (np.max(np.abs(ca - cb), axis=1) > 35)
    flags = {
        "contradiction": votes >= 1,
        "two_views": votes >= 2,
        "with_color": (votes >= 1) | different,
    }
    predictions = []
    for cam in queries:
        static, _ = render(a, cam, {})
        fg, masks = render(b, cam, flags)
        _, ia, _ = nearest(start, cam)
        _, ib, ob = nearest(end, cam)
        raw = (ob == 0) & (np.max(np.abs(ia.astype(np.int16) - ib), axis=2) > 35)
        masks.update(
            all_object=fg, hull_difference=fg & ~static, nearest_rgb=raw[1::2, 1::2]
        )
        predictions.append(
            ({"start": static, "end": fg, "nearest_end": ob[1::2, 1::2] == 0}, masks)
        )
    return predictions, {
        "start_points": len(a),
        "end_points": len(b),
        "color_only": int((different & (votes == 0)).sum()),
    }


def iou(x, y):
    return float((x & y).sum() / max(1, (x | y).sum()))


def score(name, targets, predictions):
    # Held-out images and labeled mesh surfaces are confined to this evaluator.
    from .score import surface

    dyn = surface(name, "end", "dynamic")
    sta = surface(name, "start", "static")
    rows = []
    panels = []
    for (cam, path), (sil, masks) in zip(targets, predictions, strict=True):
        rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        fg = cv2.resize(rgba[:, :, 3], (OUT, OUT), interpolation=cv2.INTER_AREA) >= 128
        d, s = buffer(dyn, cam, OUT), buffer(sta, cam, OUT)
        truth = (d < s) & fg
        row = {
            "foreground": int(fg.sum()),
            "moving": int(truth.sum()),
            "surface_coverage": float(np.isfinite(np.minimum(d, s))[fg].mean()),
        }
        for key, pred in sil.items():
            row["silhouette_" + key] = iou(pred, fg)
        for key, pred in masks.items():
            row[key + "_iou"] = iou(pred, truth)
            row[key + "_tp"] = int((pred & truth).sum())
            row[key + "_fp"] = int((pred & ~truth).sum())
        rows.append(row)

        def overlay(base, mask):
            result = np.full((OUT, OUT, 3), 239, np.uint8)
            result[base] = [115, 110, 95]
            result[mask] = [60, 130, 242]
            return result

        panels.append(
            np.hstack(
                [
                    cv2.resize(
                        rgba[:, :, :3], (OUT, OUT), interpolation=cv2.INTER_AREA
                    ),
                    overlay(sil["end"], masks["hull_difference"]),
                    overlay(sil["end"], masks["with_color"]),
                    overlay(fg, truth),
                ]
            )
        )
    cv2.imwrite(str(ROOT / f"photo_{name}.png"), np.vstack(panels))
    return rows


def run(name):
    start, end = read(name, "start"), read(name, "end")
    gaps = [np.linalg.norm(a[0][0][:3, 3] - b[0][0][:3, 3]) for a in start for b in end]
    targets = list(cameras(name, "end", "test"))
    predictions, diag = infer(start, end, [cam for cam, _ in targets])
    query_gap = min(
        np.linalg.norm(cam[0][:3, 3] - v[0][0][:3, 3])
        for cam, _ in targets
        for v in start + end
    )
    if query_gap < 1e-6:
        raise ValueError("Query camera overlaps inference frames")
    rows = score(name, targets, predictions)
    means = {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
        if key.endswith("_iou")
        or key.startswith("silhouette_")
        or key == "surface_coverage"
    }
    print(name, {k: round(v, 3) for k, v in means.items()}, diag, flush=True)
    return dict(
        name=name,
        min_query_center_gap=float(query_gap),
        min_train_center_gap=float(min(gaps)),
        **diag,
        means=means,
        views=rows,
    )


def comparison(objects):
    """First query from every fresh object, in the same order as the JSON."""
    left, top = 160, 40
    sheet = np.full((top + OUT * len(objects), left + OUT * 4, 3), 250, np.uint8)

    def label(text, x, y):
        cv2.putText(
            sheet,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (54, 46, 30),
            1,
            cv2.LINE_AA,
        )

    label("Moving IoU", 10, 26)
    for i, title in enumerate(("RGB query", "Hull diff.", "Combined", "Reference")):
        label(title, left + OUT * i + 12, 26)
    for i, obj in enumerate(objects):
        y = top + i * OUT
        panel = cv2.imread(str(ROOT / f"photo_{obj['name']}.png"))
        sheet[y : y + OUT, left:] = panel[:OUT]
        label(obj["name"].split("_")[0], 10, y + 54)
        label(f"{obj['views'][0]['with_color_iou']:.3f}", 10, y + 80)
    cv2.imwrite(str(ROOT / "photo_comparison.png"), sheet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--stage",
        action="store_true",
        help="Fetch RGB inputs and evaluation references before running",
    )
    args = parser.parse_args()
    if args.stage:
        from .data import stage

        stage(DEV if args.dev else DEV + FRESH, evaluate=True, selector=selected)
    cv2.setNumThreads(1)
    result = {}
    for group, names in (("dev", DEV), ("fresh", FRESH)):
        if args.dev and group == "fresh":
            break
        objects = [run(name) for name in names]
        means = {
            k: float(np.mean([o["means"][k] for o in objects]))
            for k in objects[0]["means"]
        }
        rng = np.random.default_rng(489)
        idx = rng.integers(len(objects), size=(10000, len(objects)))
        delta = {}
        for metric in means:
            if metric.endswith("_iou") and metric != "with_color_iou":
                diff = np.array(
                    [o["means"]["with_color_iou"] - o["means"][metric] for o in objects]
                )
                delta[metric] = {
                    "mean": float(diff.mean()),
                    "improved": int((diff > 0).sum()),
                    "paired_95": np.percentile(
                        diff[idx].mean(axis=1), [2.5, 97.5]
                    ).tolist(),
                }
        result[group] = {"means": means, "with_color_minus": delta, "objects": objects}
        if group == "fresh":
            comparison(objects)
        print(group, means, flush=True)
    path = ROOT / "photo_dev.json" if args.dev else Path("run/joint_photo.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
