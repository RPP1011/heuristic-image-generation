"""Two rate curves on existing 32x32 grids. Only scoring sees source pixels.

One curve drops low-energy pattern slots, retaining every RGB5 mean. The
other pools RGB5 (including brightness) under a fixed or adaptive cut of
the same binary rectangular tree, retaining every pattern and gain.
Rates are explicit fixed-width payloads, not measured file sizes.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import codec
from branches.decoder import _luma, _metrics, _ssim

_N = 1024
_BUDGETS = (64, 256, 512)
# The fixed tree splits x then y, most significant coordinate bit first.
_ORDER = (
    np.arange(_N).reshape((2,) * 10).transpose(5, 0, 6, 1, 7, 2, 8, 3, 9, 4).ravel()
)
_INVERSE = np.argsort(_ORDER)


def rates():
    """Assume shared dimensions, book and operating point, no entropy coding."""
    result = {}

    def add(name, colors, slots, support=0, tree=0):
        bits = 15 * colors + 12 * slots + support + tree
        result[name] = {
            "colors": colors,
            "slots": slots,
            "support_bits": support,
            "tree_bits": tree,
            "bits": bits,
            "bpp": bits / (128 * 128),
        }

    add("full", _N, _N)
    add("slots_0", _N, 0)
    for m in _BUDGETS:
        add(f"slots_{m}", _N, m, support=min(10 * m, _N))
    add("fixed_1", 1, _N)
    for m in _BUDGETS:
        add(f"fixed_{m}", m, _N)
        add(f"adaptive_{m}", m, _N, tree=2 * m - 1)
    return result


def _colors(grids):
    """Return tree means and split priorities, using 1-based heap indices."""
    n = len(grids)
    means = np.zeros((n, 2 * _N, 3), np.float32)
    means[:, _N:] = grids[..., :3].reshape(n, _N, 3)[:, _ORDER]
    loss = np.zeros((n, 2 * _N), np.float32)
    k = _N // 2
    while k:
        pair = means[:, 2 * k : 4 * k].reshape(n, k, 2, 3)
        means[:, k : 2 * k] = pair.mean(axis=2)
        delta = pair[:, :, 0] - pair[:, :, 1]
        child_loss = loss[:, 2 * k : 4 * k].reshape(n, k, 2).sum(axis=2)
        loss[:, k : 2 * k] = child_loss + (_N / (4 * k)) * (delta**2).sum(axis=2)
        k //= 2
    # Total within-node RGB SSE cannot increase on descent. Stable heap
    # order breaks ties parent-first, so every prefix is a valid split set.
    order = (-loss[:, 1:_N]).argsort(axis=1, kind="stable")
    return np.rint(means).astype(np.uint8), order


def _pool(grids, means, order, m, adaptive):
    n = len(grids)
    if adaptive:
        split = np.zeros((n, _N), bool)
        split[np.arange(n)[:, None], order[:, : m - 1] + 1] = True
        colors = means[:, 1:2]
        k = 1
        while k < _N:
            children = means[:, 2 * k : 4 * k].reshape(n, k, 2, 3)
            colors = np.where(
                split[:, k : 2 * k, None, None], children, colors[:, :, None, :]
            ).reshape(n, 2 * k, 3)
            k *= 2
    else:
        colors = means[:, m : 2 * m].repeat(_N // m, axis=1)
    out = grids.copy()
    out[..., :3] = colors[:, _INVERSE].reshape(n, 32, 32, 3)
    return out


def variants(grids):
    """Yield (name, batch) pairs. The unchanged full grid is returned by reference."""
    if grids.shape[1:] != (32, 32, 5) or grids.dtype != np.uint8:
        raise ValueError("expected Nx32x32x5 uint8 codec grids")
    yield "full", grids
    # All atoms have unit RMS, so gain squared predicts detail energy.
    # Stable descending rank keeps row-major order at equal gains.
    gains = grids[..., 4].reshape(len(grids), _N)
    order = (-(codec.GAIN[gains] ** 2)).argsort(axis=1, kind="stable")
    for m in (0, *_BUDGETS):
        out = grids.copy()
        out.reshape(len(grids), _N, 5)[
            np.arange(len(grids))[:, None], order[:, m:], 3:
        ] = 0
        yield f"slots_{m}", out
    means, splits = _colors(grids)
    yield "fixed_1", _pool(grids, means, splits, 1, False)
    for m in _BUDGETS:
        yield f"fixed_{m}", _pool(grids, means, splits, m, False)
        yield f"adaptive_{m}", _pool(grids, means, splits, m, True)


def compare(grids, book):
    """Return a dictionary of uint8 RGB reconstructions for a small batch."""
    return {
        key: np.rint(codec.render(grid, book)).astype(np.uint8)
        for key, grid in variants(grids)
    }


def _measure(grids, rgb, book):
    ref = _luma(rgb)
    output = compare(grids, book)
    rows = []
    for key in rates():
        diff = output[key].astype(np.float32) - rgb
        mse = (diff * diff).mean(axis=(1, 2, 3), dtype=np.float64)
        mae = np.abs(diff).mean(axis=(1, 2, 3), dtype=np.float64)
        rows.append(np.stack([mse, mae, _ssim(ref, _luma(output[key]))], axis=-1))
    return np.stack(rows, axis=1)


def report(ids, grids, rgb, book):
    if not len(ids) or len(ids) != len(grids) or rgb.shape != (len(ids), 128, 128, 3):
        raise ValueError("expected matching ids, grids and 128x128 RGB")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(_measure, grids[i : i + 12], rgb[i : i + 12], book)
            for i in range(0, len(ids), 12)
        ]
        rows = np.concatenate([task.result() for task in tasks])
    fields = ["psnr_db", "mae", "luma_ssim"]
    cases = rates()
    return {
        "n": len(ids),
        "rates": cases,
        "coding": "Fixed-width bits per image, excluding shared dimensions, operating point and book. 15 bits per RGB5 color and 12 per pattern+gain slot, including zero gains.",
        "slots": "Keep all DCs. Top M gain-squared, ties row-major. Support via cheaper of 10-bit indices or 1024-bit bitmap; implicit for none or all.",
        "colors": "Keep all slots. Pool all RGB5 channels including brightness to rounded means. Fixed: alternate x/y bisections. Adaptive: split the M-1 rectangles of highest total RGB5 SSE, ties breadth-first. Charge one preorder split/stop bit per visited node.",
        "metrics": "Rounded uint8 RGB, pooled MSE for PSNR (null if exact). BT.601 luma SSIM, uniform valid 7x7, population moments.",
        "overall": {
            name: dict(zip(fields, _metrics(v)))
            for name, v in zip(cases, rows.mean(axis=0))
        },
        "per_image_columns": ["id"]
        + [name + "." + field for name in cases for field in fields],
        "per_image": [
            [int(k)] + [m for v in row for m in _metrics(v)]
            for k, row in zip(ids, rows)
        ],
    }


def _align(ids, source_ids, grids):
    if (source_ids[1:] <= source_ids[:-1]).any():
        raise ValueError("expected unique sorted source IDs")
    positions = np.searchsorted(source_ids, ids)
    if (positions >= len(source_ids)).any() or not np.array_equal(
        source_ids[positions], ids
    ):
        raise ValueError("missing image IDs")
    return grids[positions]


def main():
    with (
        np.load("cache/branches/raw.npz") as raw,
        np.load("cache/scenery/samples.npz") as src,
    ):
        ids = raw["ids"]
        if not codec.heldout(ids).all():
            raise ValueError("expected only held-out source IDs")
        grids = _align(ids, src["ids"], src["grids"])
        result = report(ids, grids, raw["rgb"], np.load("run/book.npy"))
    Path("run/branch_sparse.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
