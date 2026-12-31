"""Count input records and direct color contributors in three existing shots.

Use the original renderer's foreground mask. Recompute point weights and RGB
independently and require exact native pixel agreement, before video coding.
The counts exclude indirect effects through visibility and silhouette tests.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .video import Decoder, draw, orbit, subject, timeline

ROOT = Path("cache/transfer_pose")
OUT = Path("run/video_counts.json")


def contribution(points, encoding, camera):
    """Re-evaluate motion.front.draw's foreground RGB from the same six-byte codes."""
    expected, mask = draw(points, encoding, camera)
    origin, radius, cameras, features = encoding
    xyz = np.rint((points - origin) * 128 / radius + 127.5)
    valid = ((xyz >= 0) & (xyz < 256)).all(1)
    uv, z = camera.project(origin + (xyz[valid] - 127.5) * (radius / 128))
    inside = (z > 0) & (uv > -1).all(1) & (uv < 128).all(1)
    uv, z = uv[inside], z[inside]
    data = features[valid][inside]
    corners = np.floor(uv).astype(int)[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]
    d2 = ((corners - uv[:, None]) ** 2).sum(2)
    row, col = np.nonzero((d2 < 1) & (corners >= 0).all(2) & (corners < 128).all(2))
    pixel = corners[row, col] @ [1, 128]
    active = mask.ravel()[pixel]
    row, col, pixel = row[active], col[active], pixel[active]
    separation = np.linalg.norm(
        np.stack([c.center for c in cameras]) - camera.center, axis=1
    )
    proximity = separation[data[:, 2] >> 5] / max(separation.mean(), 1e-8)
    confidence = (data[:, 2] & 31).astype(float) / 31
    weight = np.exp(
        -d2[row, col] / (2 * 0.22**2)
        - (z[row] - z.min()) * 128 / (5 * radius)
        - 3 * proximity[row]
    ) * (0.15 + confidence[row] ** 2)
    total = np.bincount(pixel, weight, minlength=mask.size)
    np.testing.assert_array_equal(total > 0, mask.ravel())
    rgb = np.full_like(expected, 232)
    packed = data[:, 0].astype(int) * 256 + data[:, 1]
    for channel, shift in enumerate((10, 5, 0)):
        colors = ((packed >> shift) & 31) * (255 / 31)
        values = np.bincount(pixel, weight * colors[row], minlength=mask.size)
        rgb[:, :, channel][mask] = np.rint(
            (values[total > 0] / total[total > 0]).clip(0, 255)
        )
    np.testing.assert_array_equal(rgb, expected)

    # Sort only the contributions to each foreground pixel. Avoid mixing
    # cumulative weights across pixels whose normalization differs greatly.
    order = np.lexsort((-weight, pixel))
    groups = np.split(weight[order], np.flatnonzero(np.diff(pixel[order])) + 1)
    n90 = np.array([1 + np.searchsorted(w.cumsum(), 0.9 * w.sum()) for w in groups])
    count = np.array([len(w) for w in groups])
    stats = {
        "in_lattice": int(valid.sum()),
        "in_camera": int(inside.sum()),
        "points_touching_foreground": len(np.unique(row)),
        "foreground_pixels": int(mask.sum()),
        "rgb_exact": True,
    }
    return stats, count, n90


def quantiles(a):
    return dict(
        zip(
            ("p10", "median", "p90"),
            np.percentile(a, [10, 50, 90]).tolist(),
            strict=True,
        )
    )


def study(name):
    trace = json.loads((ROOT / f"{name}.json").read_text())
    spec = trace["program"]
    m, enc = subject(spec["model"])
    decoder = Decoder(m, limit=0)
    yaws, values = timeline(spec, len(m["codes"]))
    np.testing.assert_array_equal(trace["screws"], m["codes"])
    np.testing.assert_array_equal(trace["parents"], m["parent"])
    np.testing.assert_array_equal(trace["order"], decoder.order)
    np.testing.assert_array_equal(
        trace["frames"], np.column_stack((np.arange(len(yaws)), yaws, values))
    )
    assert len(m["points"]) == len(enc[-1]) == len(decoder.x)
    rows = []
    all_counts = []
    all_n90 = []
    for i in np.linspace(0, len(yaws) - 1, 5, dtype=int):
        points = decoder.forward(values[i] / 255.0)
        camera = orbit(*enc[:2], yaws[i])
        camera.focal *= trace["zoom"]
        camera.principal = np.asarray(trace["principal"])
        stats, count, n90 = contribution(points, enc, camera)
        rows.append(
            {
                "frame": int(i),
                **stats,
                "direct": quantiles(count),
                "n90": quantiles(n90),
            }
        )
        all_counts.append(count)
        all_n90.append(n90)
    return {
        "model": spec["model"],
        "frames": len(values),
        "controls": values.shape[1],
        "camera_yaw": bool(np.ptp(yaws) > 0),
        "points_per_frame": len(decoder.x),
        "points_in_motion_masks": int(decoder.mask.any(axis=0).sum()),
        "frame_count_x_points": len(values) * len(decoder.x),
        "pooled_direct": quantiles(np.concatenate(all_counts)),
        "pooled_n90": quantiles(np.concatenate(all_n90)),
        "sampled_frames": rows,
    }


def main():
    cv2.setNumThreads(1)
    result = {
        "method": "All surface records enter each frame. Sample first, quartiles and last from the saved traces. Pool foreground pixels of 128x128 native renders. Direct counts all nonzero color weights. n90 counts the largest weights required to reach 90% of the total for one pixel. Reuse the original silhouette and verify every RGB byte before enlargement or video compression.",
        "shots": {},
    }
    for name in ("program", "chair", "retarget"):
        row = study(name)
        result["shots"][name] = row
        print(
            name,
            {key: value for key, value in row.items() if key != "sampled_frames"},
            flush=True,
        )
    OUT.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
