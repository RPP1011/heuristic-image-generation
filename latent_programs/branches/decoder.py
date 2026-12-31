"""Separate encoder search, gray detail capacity and missing chromatic detail.

For each cell write X[p,c] = mean[c] + d[p] + chroma[p,c], where d
is centered channel-average intensity. Chroma sums to zero across channels
at each pixel and across pixels in each channel. With a zero-mean unit-RMS
atom A, *before* clipping and rounding, the RGB MSE is exactly

    mean((mean - dc)**2) + mean(chroma**2) + mean(d**2)
    + gain**2 - 2*gain*mean(d*A).

Thus nearest DC, maximum correlation (gains are nonnegative), and nearest
gain solve the full discrete search. The refined probe targets violations of
this separation from clipping and rounding. It is local, not a global bound.
Oracles use raw image information and are diagnostic, not encodable outputs.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

import codec

_BITS = {
    "baseline": 27,
    "refined": 27,
    "two_slot": 39,
    "gray_oracle": None,
    "color_oracle": None,
}
_MID = (codec.GAIN[:-1] + codec.GAIN[1:]) / 2


def _cells(x):
    n, h, w, _ = x.shape
    return (
        x.reshape(n, h // 4, 4, w // 4, 4, 3)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(-1, 3, 16)
    )


def _image(x, shape):
    n, h, w, _ = shape
    tiled = x.reshape(n, h // 4, w // 4, 3, 4, 4).transpose(0, 1, 4, 2, 5, 3)
    return tiled.reshape(shape).astype(np.uint8)


def _match(scores):
    ids = scores.argmax(axis=1)
    gains = np.searchsorted(_MID, scores[np.arange(len(ids)), ids], side="right")
    return ids, gains


def _pixels(dc, detail):
    return np.rint((dc + detail[:, None, :]).clip(0, 255))


def _errors(target, actual):
    diff = target - actual
    return np.einsum("ijk,ijk->ij", diff, diff)


def _refine(target, book, scores, dc, first, best):
    """Test top three atoms at neighboring gain levels, then neighboring DCs."""
    selected = first.copy()
    best = best.copy()
    best_loss = _errors(target, best).sum(axis=1)
    for rank in range(min(3, len(book))):
        ids, levels = _match(scores)
        scores[np.arange(len(ids)), ids] = -np.inf
        atom = book[ids]
        for offset in (1, -1) if rank == 0 else (0, 1, -1):
            gain = codec.GAIN[(levels + offset).clip(0, len(codec.GAIN) - 1)]
            detail = atom * gain[:, None]
            trial = _pixels(dc, detail)
            loss = _errors(target, trial).sum(axis=1)
            take = loss < best_loss
            selected[take] = detail[take]
            best[take] = trial[take]
            best_loss[take] = loss[take]
    # With shape and gain fixed the channels separate, so two passes
    # cover the full 3x3x3 neighborhood of color codes.
    losses = _errors(target, best)
    for offset in (-1, 1):
        base = codec.rgb((codec.color_code(dc).astype(np.int16) + offset).clip(0, 31))
        trial = _pixels(base, selected)
        loss = _errors(target, trial)
        take = loss < losses
        best[take] = trial[take]
        losses[take] = loss[take]
    return best


def compare(rgb, book):
    """Return a dict of five clipped and rounded uint8 NHWC reconstructions."""
    if (
        rgb.ndim != 4
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or any(n % 4 for n in rgb.shape[1:3])
    ):
        raise ValueError("expected batched uint8 RGB with sides divisible by four")
    target = _cells(rgb).astype(np.float32)
    mean = codec.dc(rgb).reshape(-1, 3, 1)
    dc = codec.rgb(codec.color_code(mean))
    detail = codec.detail(rgb)
    gray = detail.reshape(-1, 16)
    scores = (detail @ book.T / 16).reshape(-1, len(book))
    ids, levels = _match(scores)
    first = book[ids] * codec.GAIN[levels, None]
    base = _pixels(dc, first)
    refined = _refine(target, book, scores, dc, first, base)
    # Add to the *unclipped* signal. The spare slot may always be zero.
    ids, levels = _match((gray - first) @ book.T / 16)
    second = book[ids] * codec.GAIN[levels, None]
    two = _pixels(dc, first + second)
    skip = _errors(target, two).sum(axis=1) > _errors(target, base).sum(axis=1)
    two[skip] = base[skip]
    chroma = target - mean - gray[:, None, :]
    return {
        "baseline": _image(base, rgb.shape),
        "refined": _image(refined, rgb.shape),
        "two_slot": _image(two, rgb.shape),
        "gray_oracle": _image(_pixels(dc, gray), rgb.shape),
        "color_oracle": _image(_pixels(dc + chroma, first), rgb.shape),
    }


def _window(x):
    return uniform_filter(x, size=(1, 7, 7))[:, 3:-3, 3:-3]


def _luma(rgb):
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = _window(gray)
    return gray, mean, _window(gray * gray) - mean * mean


def _ssim(a, b):
    x, m, v = a
    y, n, w = b
    cov = _window(x * y) - m * n
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = (2 * m * n + c1) * (2 * cov + c2) / ((m * m + n * n + c1) * (v + w + c2))
    return s.mean(axis=(1, 2), dtype=np.float64)


def _measure(rgb, book):
    ref = _luma(rgb)
    result = []
    outputs = compare(rgb, book)
    for name in _BITS:
        output = outputs[name]
        diff = output.astype(np.float32) - rgb
        mse = (diff * diff).mean(axis=(1, 2, 3), dtype=np.float64)
        mae = np.abs(diff).mean(axis=(1, 2, 3), dtype=np.float64)
        result.append(np.stack([mse, mae, _ssim(ref, _luma(output))], axis=-1))
    return np.stack(result, axis=1)


def _metrics(row):
    mse, mae, ssim = row
    return [
        round(float(10 * np.log10(255**2 / mse)), 5) if mse else None,
        round(float(mae), 5),
        round(float(ssim), 7),
    ]


def report(ids, rgb, book):
    """Pool RGB errors before converting to dB. Exact matches have null PSNR."""
    if book.shape != (256, 16) or not np.isfinite(book).all():
        raise ValueError("expected 256 finite 4x4 atoms")
    zero = float(np.max(np.abs(book.mean(axis=1))))
    energy = float(np.max(np.abs((book * book).mean(axis=1) - 1)))
    if max(zero, energy) > 1e-4:
        raise ValueError("the pre-clipping optimum requires zero mean, unit RMS")
    if len(ids) != len(rgb) or not len(ids) or min(rgb.shape[1:3]) < 7:
        raise ValueError(
            "need paired ids and images at least seven pixels wide and high"
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(_measure, rgb[i : i + 12], book) for i in range(0, len(rgb), 12)
        ]
        rows = np.concatenate([task.result() for task in tasks])
    fields = ["psnr_db", "mae", "luma_ssim"]
    return {
        "n": len(ids),
        "bits_per_cell": _BITS,
        "methods": {
            "baseline": "Nearest RGB5 means, max correlation atom and nearest gain. Analytic pre-clip RGB MSE optimum for centered unit-RMS atoms.",
            "refined": "Local rounded/clipped search of top three atoms and +/- one gain level, then +/- one RGB5 level per channel.",
            "two_slot": "Baseline plus same-book residual match or zero, retaining the lower rounded/clipped RGB SSE.",
            "gray_oracle": "Replace atom by exact centered arithmetic channel average. Requires source detail.",
            "color_oracle": "Add exact within-cell variation orthogonal to the gray axis to the baseline before clipping. Requires source detail.",
        },
        "book_max_abs_mean": zero,
        "book_max_abs_energy_error": energy,
        "metrics": "Rounded uint8 RGB. PSNR from pooled MSE (null if exact). BT.601 luma SSIM, 7x7 uniform valid windows, population moments.",
        "overall": {
            name: dict(zip(fields, _metrics(v)))
            for name, v in zip(_BITS, rows.mean(axis=0))
        },
        "per_image_columns": ["id"]
        + [name + "." + field for name in _BITS for field in fields],
        "per_image": [
            [int(k)] + [m for v in row for m in _metrics(v)]
            for k, row in zip(ids, rows)
        ],
    }


def main():
    with np.load("cache/branches/raw.npz") as data:
        result = report(data["ids"], data["rgb"], np.load("run/book.npy"))
    Path("run/branch_decoder.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
