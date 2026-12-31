"""Fixed plane sweep and a quantized point renderer on the local uCO3D preview."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("cache/motion")
TARGET = (2, 5, 8, 11)
SOURCE = tuple(i for i in range(12) if i not in TARGET)
N = 128
MAX_POINTS = 16384
METHODS = (
    "nearest",
    "blend",
    "mean",
    "flat",
    "stereo",
    "wrong_camera",
    "stereo_uniform",
    "flat_confidence",
)
Y, X = np.mgrid[:N, :N].astype("f")
PIXELS = np.stack([X, Y], axis=-1)


@dataclass
class Camera:
    rotation: np.ndarray
    center: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    k1: float

    def project(self, points):
        cam = (points - self.center) @ self.rotation
        z = cam[..., 2]
        xy = cam[..., :2] / np.maximum(z[..., None], 1e-5)
        gain = 1 + self.k1 * (xy[..., 0] ** 2 + xy[..., 1] ** 2)
        return self.principal - self.focal * xy * gain[..., None], z

    def rays(self, pixels):
        distorted = (self.principal - pixels) / self.focal
        xy = distorted
        for _ in range(4):
            xy = distorted / (1 + self.k1 * (xy * xy).sum(axis=-1, keepdims=True))
        return (
            np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1) @ self.rotation.T
        )


def camera(data, i, j):
    """uCO3D uses world row vectors, x left, y up and isotropic NDC."""
    r = data["R"][i, j]
    hw = data["source_hw"][i, j].astype("f")
    scale = 64 * hw.min() / hw[::-1]
    return Camera(
        r,
        -r @ data["T"][i, j],
        data["focal_length"][i, j] * scale,
        63.5 - data["principal_point"][i, j] * scale,
        float(data["distortion"][i, j, 0]),
    )


def frame(cameras):
    """Origin from least squares intersection of observed principal rays."""
    d = np.stack([cam.rotation[:, 2] for cam in cameras])
    centers = np.stack([cam.center for cam in cameras])
    proj = np.eye(3) - d[:, :, None] * d[:, None, :]
    origin = (
        np.linalg.solve(proj.sum(0), (proj @ centers[:, :, None]).sum(0))
        .ravel()
        .astype("f")
    )
    radius = np.median(np.linalg.norm(centers - origin, axis=1))
    if radius <= 0:
        raise ValueError("need distinct cameras")
    return origin, float(radius)


def _neighbors(cameras, target):
    return np.argsort([np.linalg.norm(c.center - target.center) for c in cameras])


def _sample(image, xy):
    return cv2.remap(
        image,
        xy.reshape(-1, xy.shape[-2], 2).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def sweep(images, cameras, i, origin, radius):
    """Compute one observed depth map from RGB agreement in other cameras."""
    cam = cameras[i]
    depth = (origin - cam.center) @ cam.rotation[:, 2]
    # Concentrate plane samples near the optical-axis intersection.
    offsets = np.r_[
        np.linspace(-0.40, -0.18, 9, endpoint=False),
        np.linspace(-0.18, 0.18, 49),
        np.linspace(0.20, 0.65, 14),
    ].astype("f")
    planes = depth + offsets * radius
    # Sample at 2 px intervals for the compact cloud. Compare projected patches
    # using neighboring rays rather than assuming fronto-parallel image patches.
    pix = PIXELS[1::2, 1::2]
    rays = cam.rays(pix)
    points = cam.center + rays[None] * planes[:, None, None, None]
    base = images[i, 1::2, 1::2]
    best = np.full(points.shape[:-1], 90, np.float32)
    second = best.copy()
    others = [k for k in _neighbors(cameras, cam) if k != i][:4]
    for j in others:
        xy, z = cameras[j].project(points)
        sampled = _sample(images[j], xy).reshape(points.shape)
        cost = np.abs(sampled - base).mean(axis=-1)
        valid = (
            (z > 0)
            & (xy[..., 0] >= 0)
            & (xy[..., 0] <= 127)
            & (xy[..., 1] >= 0)
            & (xy[..., 1] <= 127)
        )
        cost = np.where(valid, np.minimum(cost, 60), 90).astype("f")
        # cv2 channels are independent depth planes.
        patches = cv2.blur(np.moveaxis(cost, 0, -1), (3, 3)).transpose(2, 0, 1)
        cost = 0.30 * cost + 0.70 * patches
        second = np.minimum(second, np.maximum(best, cost))
        best = np.minimum(best, cost)
    evidence = 0.65 * best + 0.35 * second
    cost = evidence + 18 * np.abs(offsets[:, None, None])
    selected = cost.argmin(axis=0)
    match = np.take_along_axis(evidence, selected[None], axis=0)[0]
    return planes[selected], match


def _pack(xyz, rgb, view, quality, origin, radius):
    """One sample per spatial voxel, up to 16K. Six bytes per point."""
    coords = np.rint((xyz - origin) * (128 / radius) + 127.5)
    valid = ((coords >= 0) & (coords < 256)).all(axis=1)
    coords = coords[valid].astype(np.uint8)
    rgb, view, quality = rgb[valid], view[valid], quality[valid]
    key = coords.astype(int) @ [65536, 256, 1]
    # A deterministic sample spreads coverage even in low-texture regions.
    rng = np.random.default_rng(1321)
    order = np.argsort(-(0.25 + quality) * rng.uniform(0.2, 1, len(coords)))
    _, first = np.unique(key[order], return_index=True)
    take = order[np.sort(first)[:MAX_POINTS]]
    q = np.rint(rgb[take] * (31 / 255)).astype(np.uint16)
    packed = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    # 3 bits of source viewing sector and 5 bits of confidence.
    tag = view[take] * 32 + np.rint(np.clip(quality[take], 0, 1) * 31)
    return np.column_stack([coords[take], packed >> 8, packed & 255, tag]).astype(
        np.uint8
    )


def reconstruct(rgb, cameras):
    """Factor depth and confidence controls without accessing query cameras or RGB."""
    if len(cameras) != 8 or rgb.shape != (8, N, N, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected eight 128×128 RGB byte frames and cameras")
    origin, radius = frame(cameras)
    images = rgb.astype("f")
    depths, costs = zip(
        *(sweep(images, cameras, i, origin, radius) for i in range(len(cameras))),
        strict=True,
    )
    positions, planes, weights = [], [], []
    for i, cam in enumerate(cameras):
        rays = cam.rays(PIXELS[1::2, 1::2])
        pt = cam.center + rays * depths[i][..., None]
        agreement = np.zeros_like(depths[i])
        for j, other in enumerate(cameras):
            if i == j:
                continue
            xy, z = other.project(pt)
            estimate = _sample(depths[j], (xy - 1) / 2)
            diff = np.abs(_sample(images[j], xy) - images[i, 1::2, 1::2]).mean(-1)
            valid = (z > 0) & (xy >= 0).all(-1) & (xy < 128).all(-1)
            agreement += valid * (np.abs(estimate - z) < 0.025 * radius) * (diff < 28)
        quality = np.exp(-costs[i] / 32) * (0.25 + 0.75 * np.minimum(agreement / 2, 1))
        weights.append(quality)
        positions.append(pt)
        planes.append(cam.center + rays * ((origin - cam.center) @ cam.rotation[:, 2]))
    colors = images[:, 1::2, 1::2].reshape(-1, 3)
    views = np.repeat(np.arange(len(cameras)), 64 * 64)
    clouds = {}
    for key, xyz, quality in [
        ("stereo", positions, weights),
        ("flat", planes, np.ones_like(weights)),
        ("stereo_uniform", positions, np.ones_like(weights)),
        ("flat_confidence", planes, weights),
    ]:
        clouds[key] = _pack(
            np.reshape(xyz, (-1, 3)), colors, views, np.ravel(quality), origin, radius
        )
    return clouds, origin, radius


def render(cloud, origin, radius, cameras, target):
    """Splat only quantized 3D points. No source RGB buffers are passed here."""
    pts = origin + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    packed = cloud[:, 3].astype(np.uint16) * 256 + cloud[:, 4]
    colors = np.column_stack([packed >> 10, (packed >> 5) & 31, packed & 31]).astype(
        "f"
    ) * (255 / 31)
    view = cloud[:, 5] >> 5
    confidence = (cloud[:, 5] & 31) / 31
    xy, z = target.project(pts)
    visible = (z > 0) & (xy >= 0).all(-1) & (xy < 127).all(-1)
    xy, z, colors = xy[visible], z[visible], colors[visible]
    distance = np.array(
        [np.linalg.norm(c.center - target.center) / radius for c in cameras]
    )
    direction = np.exp(-4.0 * (distance - distance.min()))
    weight = direction[view[visible]] * (0.05 + confidence[visible] ** 2)
    # Soft z weighting prefers nearer points and avoids sparse hard z-buffer holes.
    weight *= np.exp(-3 * (z / radius - 1))
    buffer = np.zeros((N, N, 4), np.float32)
    x, y = np.floor(xy).astype(int).T
    for du, dv in ((0, 0), (0, 1), (1, 0), (1, 1)):
        scale = (
            weight * (1 - np.abs(x + du - xy[:, 0])) * (1 - np.abs(y + dv - xy[:, 1]))
        )
        np.add.at(
            buffer, (y + dv, x + du), np.column_stack([colors * scale[:, None], scale])
        )
    layer = cv2.GaussianBlur(buffer, (0, 0), 0.85)
    coverage = np.mean(layer[:, :, 3] > 1e-4)
    # Broader splats fill unsupported pixels, without reading the target.
    for sigma in (1.8, 4, 9, 22, 40):
        broad = cv2.GaussianBlur(buffer, (0, 0), sigma)
        amount = 0.003 / (0.003 + layer[:, :, 3:])
        layer = layer * (1 - amount) + broad * amount
    out = layer[:, :, :3] / np.maximum(layer[:, :, 3:], 1e-12)
    return np.rint(out.clip(0, 255)).astype(np.uint8), float(coverage)


def metrics(reference, predicted):
    """MAE in RGB bytes, per-frame PSNR and local luminance SSIM."""
    a, b = reference.astype("f"), predicted.astype("f")
    change = np.abs(a - b)
    x, y = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (a, b)]

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    u, v = blur(x), blur(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    contrast = (2 * (blur(x * y) - u * v) + c2) / (
        blur(x * x + y * y) - u * u - v * v + c2
    )
    ssim = contrast * (2 * u * v + c1) / (u * u + v * v + c1)
    return {
        "mae": float(change.mean()),
        "center_mae": float(change[32:96, 32:96].mean()),
        "psnr": float(10 * np.log10(255**2 / max(float((change**2).mean()), 1e-12))),
        "ssim": float(ssim[5:-5, 5:-5].mean()),
    }


def generate(rgb, cameras, targets):
    """Receive exactly the eight source images. Only poses are supplied for queries."""
    clouds, origin, radius = reconstruct(rgb, cameras)
    records = []
    for target in targets:
        neighbors = _neighbors(cameras, target)[:2]
        predictions = {
            "nearest": rgb[neighbors[0]],
            "blend": np.rint(rgb[neighbors].mean(axis=0)).astype(np.uint8),
            "mean": np.rint(rgb.mean(axis=0)).astype(np.uint8),
        }
        coverage = {}
        for kind, cloud in clouds.items():
            predictions[kind], coverage[kind] = render(
                cloud, origin, radius, cameras, target
            )
        records.append((predictions, neighbors, coverage))
    for j, (predictions, _, _) in enumerate(records):
        predictions["wrong_camera"] = records[(j + 2) % len(targets)][0]["stereo"]
    # At rendering time only source camera centers, origin and radius are needed.
    overhead = 3 * len(cameras) * 4 + 4 * 4
    return records, {key: cloud.nbytes + overhead for key, cloud in clouds.items()}


def summary(rows):
    return {
        m: {
            k: float(np.mean([r["scores"][m][k] for r in rows]))
            for k in rows[0]["scores"][m]
        }
        for m in METHODS
    }


def sheet(examples):
    columns = [
        "Nearest",
        "Two-view mix",
        "Flat depth",
        "Stereo",
        "Reference",
        "Stereo",
        "Reference",
    ]
    size = 148
    canvas = Image.new(
        "RGB",
        (24 + 165 + len(columns) * (size + 8), 130 + len(examples) * (size + 9)),
        "#f5f6f1",
    )
    draw = ImageDraw.Draw(canvas)

    def text(x, y, label, pixels=15, bold=False, color="#223738"):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), label, font=ImageFont.truetype(name, pixels), fill=color)

    text(16, 11, "Novel camera views from quantized 3D points", 28, True)
    text(
        16,
        53,
        "Eight observed views per sequence. Every stereo render uses the same 3D points for its row.",
        16,
    )
    for idx, col in enumerate(columns):
        x = 172 + idx * (size + 8)
        text(
            x,
            91,
            ("05   " if idx < 5 else "08   ") + col,
            14,
            True,
            "#006f60" if col == "Stereo" else "#223738",
        )
    for i, (name, frames) in enumerate(examples):
        y = 117 + i * (size + 9)
        text(16, y + 49, name.replace("_", " "), 16, True)
        text(16, y + 77, "uCO3D", 13, color="#617574")
        for j, frame_ in enumerate(frames):
            canvas.paste(
                Image.fromarray(frame_).resize((size, size), Image.Resampling.BICUBIC),
                (172 + j * (size + 8), y),
            )
    canvas.save(ROOT / "view3d.png")


def main():
    cv2.setNumThreads(1)
    with np.load(ROOT / "real.npz", allow_pickle=False) as f:
        data = dict(f)
    rows, scenes, examples = [], [], []
    for i, name in enumerate(data["classes"]):
        cameras = [camera(data, i, j) for j in SOURCE]
        targets = [camera(data, i, j) for j in TARGET]
        rgb = data["rgb"][i, list(SOURCE)]
        records, sizes = generate(rgb, cameras, targets)
        subset = []
        for j, (pred, neighbors, coverage) in zip(TARGET, records, strict=True):
            reference = data["rgb"][i, j]
            subset.append(
                {
                    "sequence": str(data["ids"][i]),
                    "view": j,
                    "neighbors": [SOURCE[k] for k in neighbors],
                    "coverage": coverage,
                    "scores": {m: metrics(reference, pred[m]) for m in METHODS},
                }
            )
        rows.extend(subset)
        scenes.append(
            {
                "sequence": str(data["ids"][i]),
                "category": str(name),
                "bytes": sizes,
                "scores": summary(subset),
            }
        )
        print(
            name,
            {m: round(t["mae"], 2) for m, t in scenes[-1]["scores"].items()},
            flush=True,
        )
        first, second = records[1][0], records[2][0]
        examples.append(
            (
                str(name),
                [first[k] for k in ("nearest", "blend", "flat", "stereo")]
                + [data["rgb"][i, 5], second["stereo"], data["rgb"][i, 8]],
            )
        )
    report = {
        "source": SOURCE,
        "code": "16,384 XYZ8/RGB5/source3/confidence5 points plus 28 float32 values for the world frame and eight camera centers. Each control uses its own cloud.",
        "controls": {
            "nearest": "Nearest source camera center, no warp.",
            "blend": "Equal mix of the two nearest source images.",
            "mean": "Average of all eight source images.",
            "flat": "Constant axial depth per source through the estimated origin, equal confidence.",
            "stereo": "Sweep depths with multiview confidence.",
            "wrong_camera": "Stereo cloud rendered at the query two held-out slots further around the sequence.",
            "stereo_uniform": "Sweep depths with equal confidence.",
            "flat_confidence": "Constant axial depth per source through the origin, stereo confidence.",
        },
        "target": TARGET,
        "point_limit": MAX_POINTS,
        "scene_count": len(scenes),
        "frame_count": len(rows),
        "metrics": summary(rows),
        "per_scene": scenes,
        "frames": rows,
        "stereo_wins_mae": {
            m: sum(r["scores"]["stereo"]["mae"] < r["scores"][m]["mae"] for r in scenes)
            for m in METHODS
            if m != "stereo"
        },
        "coverage": {
            m: float(np.mean([r["coverage"][m] for r in rows]))
            for m in ("flat", "stereo")
        },
    }
    print({k: v for k, v in report.items() if k not in ("frames", "per_scene")})
    sheet(examples)
    Path("run/motion_view3d.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
