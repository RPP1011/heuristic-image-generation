"""How many scene codes supply the direct RGB blend at a rendered pixel?"""

import json
from pathlib import Path

import cv2
import numpy as np

from . import locked, resolve
from . import view3d as v
from .anchor_replay import load
from .return_eval import CACHE, OUT

SIGMAS = (1.35, 2, 4, 8, 16, 32)


def quantiles(values):
    return dict(
        zip(
            ("p10", "median", "p90", "max"),
            np.quantile(values, [0.1, 0.5, 0.9, 1]).tolist(),
            strict=True,
        )
    )


def factors(pix):
    """Multiscale mix coefficients after fixing geometry and consistency."""
    a = cv2.GaussianBlur(pix, (0, 0), SIGMAS[0])
    parts = [np.ones_like(a[:, :, -1])]
    for scale in SIGMAS[1:]:
        broad = cv2.GaussianBlur(pix, (0, 0), scale)
        mix = 0.0002 / (0.0002 + a[:, :, -1:])
        a = a * (1 - mix) + broad * mix
        parts = [p * (1 - mix[:, :, 0]) for p in parts] + [mix[:, :, 0]]
    return np.stack(parts) / np.maximum(1e-12, a[:, :, 3])


def measure(cloud, o, r, cams, target, pixels):
    keep, xy, codes, w, pix = locked._prepare(cloud, o, r, cams, target)
    raw = resolve._interpolate(pix, 1.35, 0.0002)
    rendered = cv2.bilateralFilter(raw.astype("f"), 7, 60, 2)
    guide = locked._guide(raw)
    coeff = factors(pix)
    # Matrix rows are 1D Gaussian responses with the same reflected borders.
    kernels = [cv2.GaussianBlur(np.eye(128, dtype="f"), (1, 0), s) for s in SIGMAS]
    border = np.pad(np.arange(128), 3, mode="reflect")
    x, y = np.floor(xy).astype(int).T
    splats = []
    for du, dv in ((0, 0), (0, 1), (1, 0), (1, 1)):
        scale = w * (1 - np.abs(x + du - xy[:, 0])) * (1 - np.abs(y + dv - xy[:, 1]))
        splats.append((y + dv, x + du, scale))
    rgb = codes.astype(float) * (255 / 31)
    records = []
    for u, vv in pixels:
        # Pull one output pixel through its 29 bilateral taps, six separable
        # blurs, and finally the four input corners of each projected code.
        yy = border[vv : vv + 7]
        xx = border[u : u + 7]
        taps = np.zeros((7, 7))
        for (a, b), weight in guide:
            taps[a.start, b.start] = weight[vv, u, 0]
        kernel = np.zeros((128, 128))
        for part, g in zip(coeff, kernels, strict=True):
            kernel += g[yy].T @ (taps * part[np.ix_(yy, xx)]) @ g[xx]
        mass = sum(kernel[yi, xi] * scale for yi, xi, scale in splats)
        error = float(np.max(np.abs(mass @ rgb - rendered[vv, u])))
        if not np.isclose(mass.sum(), 1, atol=2e-5) or error > 0.02:
            raise ValueError((u, vv, mass.sum(), error))
        mass /= mass.sum()
        order = np.argsort(-mass)
        cdf = np.cumsum(mass[order])
        counts = (np.searchsorted(cdf, [0.5, 0.9, 0.99]) + 1).tolist()
        records.append(
            {
                "pixel": [int(u), int(vv)],
                "n50": counts[0],
                "n90": counts[1],
                "n99": counts[2],
                "top64": float(cdf[min(63, len(cdf) - 1)]),
                "effective": float(1 / (mass @ mass)),
                "error": error,
                "largest_id": int(np.flatnonzero(keep)[order[0]]),
                "largest_share": float(cdf[0]),
            }
        )
    return {"total": len(cloud), "projected": int(keep.sum()), "samples": records}


def main():
    cv2.setNumThreads(1)
    scenes = json.loads(OUT.read_text())["scenes"]
    xy = np.arange(8, 128, 16)
    pixels = np.stack(np.meshgrid(xy, xy), axis=-1).reshape(-1, 2)
    frames = []
    for i, rec in enumerate(scenes):
        scene, o, r, cams = load(i, rec, split="return", cache=CACHE)
        for j in v.TARGET:
            data = measure(
                scene.base, o, r, [cams[k] for k in v.SOURCE], cams[j], pixels
            )
            frames.append({"scene": rec["id"], "view": j, **data})
        print(i, flush=True)
    samples = [p for a in frames for p in a["samples"]]
    summary = {
        k: quantiles([p[k] for p in samples])
        for k in ("n50", "n90", "n99", "effective", "top64", "largest_share", "error")
    }
    summary["projected"] = quantiles([a["projected"] for a in frames])
    print(summary)
    Path("run/motion_contributors.json").write_text(
        json.dumps({"summary": summary, "views": frames}, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
