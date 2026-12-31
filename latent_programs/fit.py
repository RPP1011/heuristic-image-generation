"""Run on CUDA. Learn a shared dictionary by fitting unit RMS patch directions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from codec import (
    color_code,
    dc,
    dct,
    detail,
    heldout,
    manual,
    normalize,
    rgb,
    unpack,
)


def kmeans(x, k, steps, sphere=False):
    # x is [samples, features]. Chunk the assignment to bound peak GPU memory.
    d = x.shape[-1]
    centers = x[torch.randperm(len(x), device=x.device)[:k]].clone()
    for _ in range(steps):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=x.device)
        for batch in x.split(16384):
            ix = (batch @ centers.T - 0.5 * centers.square().sum(1)).argmax(1)
            sums.index_add_(0, ix, batch)
            counts.scatter_add_(0, ix, torch.ones_like(ix, dtype=x.dtype))
        means = sums / counts.clamp_min(1)[:, None]
        if sphere:
            means = torch.nn.functional.normalize(means, dim=1) * d**0.5
        centers = torch.where(counts[:, None] > 0, means, centers)
    return centers.cpu().numpy()


def draw(files, count, rng):
    patches, audit = [], []
    for path in files:
        with np.load(path) as f:
            x = f["x"]
            test = heldout(f["id"])
        audit.append(x[test][:16])
        ix = rng.choice(np.flatnonzero(~test), count)
        # Sample at both scales, leave out flat cells.
        for size in (32, 128):
            a = x if size == 128 else dc(x)
            r, c = rng.integers(0, size // 4, (2, count)) * 4
            p = (
                a[
                    ix[:, None, None],
                    r[:, None, None] + np.arange(4)[:, None],
                    c[:, None, None] + np.arange(4),
                ]
                .mean(-1, dtype=np.float32)
                .reshape(-1, 16)
            )
            patches.append(normalize(p[p.std(1) > 2]))
    return np.vstack(patches), np.vstack(audit)


def audit(x, book):
    import codec

    # Same 27 bits per cell. A DCT pair index and two signed levels fit in 12 bits.
    mse = {}
    for name, b in [("fixed", manual()), ("learned", book)]:
        y = codec.render(codec.encode(x, b), b)
        mse[name] = float(((x - y) ** 2).mean())
    base = rgb(color_code(dc(x))).repeat(4, 1).repeat(4, 2)
    mse["flat"] = float(((x - base) ** 2).mean())
    coef = detail(x) @ dct().T / 16
    idx = np.abs(coef).argsort(-1)[..., -2:]
    a = np.take_along_axis(coef, idx, -1)
    levels = np.array([-44, -15, -4, 4, 15, 44], np.float32)
    q = levels[np.abs(a[..., None] - levels).argmin(-1)]
    y = np.clip(base + unpack((dct()[idx] * q[..., None]).sum(-2))[..., None], 0, 255)
    mse["dct2"] = float(((x - y) ** 2).mean())
    return {k: round(float(10 * np.log10(255**2 / v)), 4) for k, v in mse.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = time.time()
    rng = np.random.default_rng(23)
    torch.manual_seed(23)
    files = sorted(Path("cache").glob("coco*.npz"))
    if args.pilot:
        files = files[:2]
    else:
        assert len(files) == 40
    p, x = draw(files, 18000, rng)
    print("patches", len(p), "test images", len(x), flush=True)
    book = normalize(kmeans(torch.tensor(p, device="cuda"), 256, 24, True))
    stats = {
        "patches": len(p),
        "images": len(x),
        "psnr_db": audit(x, book),
        "gpu": torch.cuda.get_device_name(),
        "seconds": round(time.time() - start, 1),
    }
    print(stats)
    out = Path("pilot" if args.pilot else "run")
    out.mkdir(exist_ok=True)
    np.save(out / "book.npy", book)
    (out / "codec.json").write_text(json.dumps(stats, indent=2) + "\n")
