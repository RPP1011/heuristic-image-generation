"""Isolated RGB evaluation of withheld signed contrasts, with no access from generation."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from backdrops.haar import split
from codec import encode
from confluence.code import book, decode
from discovery.freeze import digest
from discovery.hidden import interval
from quality.data import sources
from quality.report import LABELS, features

from .choice import quantize
from .data import ROOT
from .field import predict

METHODS = ["zero", "reverse", "conditional", "linked", "oracle"]
COLUMNS = ["signed_mse", "rgb_mse", "psnr", "edge_error", "inside_error", *LABELS]


def error(truth, detail, y, pred):
    rgb = y.astype(float) - truth
    mse = np.mean(rgb**2)
    d = (
        np.abs(np.diff(rgb, axis=1)) + np.abs(np.diff(rgb, axis=0).transpose(1, 0, 2))
    ) / 2
    mask = np.arange(1, 256) % 4 == 0
    return np.r_[
        np.mean((pred - detail) ** 2),
        mse,
        10 * np.log10(255**2 / mse),
        d[:, mask].mean(),
        d[:, ~mask].mean(),
        features(y),
    ]


def forecast(x):
    signed = predict(x)
    empty = np.zeros_like(signed)
    return [
        (v, quantize(x, v, linked=link))
        for v, link in [
            (empty, False),
            (-signed, False),
            (signed, False),
            (signed, True),
        ]
    ]


def evaluate(content):
    cv2.setNumThreads(1)
    rgb = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    h, w = rgb.shape[:2]
    size = min(h, w)
    i, j = (h - size) // 2, (w - size) // 2
    truth = cv2.resize(
        rgb[i : i + size, j : j + size], (256, 256), interpolation=cv2.INTER_AREA
    ).astype(float)
    x = split(truth)[0] * (31 / 255)
    predictions = forecast(x)
    detail = split(truth.mean(2))[1]
    known = quantize(x, detail)
    predictions.append((detail, known))
    reference = encode(truth[None], book())[0]
    difference = (reference != known).sum((0, 1))
    rows = [error(truth, detail, decode({"tokens": q}), p) for p, q in predictions]
    return np.stack(rows), difference


def select():
    import pyarrow.parquet as pq

    folder = Path("run/quality")
    path = next(Path("cache/knowledge").glob("val-00001-of-00002-*.parquet"))
    expected = json.loads((folder / "ceiling.json").read_text())["sha256"]
    assert digest(path) == expected
    skip = sources() | set(np.load(folder / "validation.npz")["ids"])
    first = np.load(folder / "ceiling.npz")["ids"].tolist()
    seen = set()
    ids = []
    data = []
    for batch in pq.ParquetFile(path).iter_batches(20, columns=["image_id", "image"]):
        for r in batch.to_pylist():
            uid = str(r["image_id"])
            if uid in skip or uid in seen:
                continue
            seen.add(uid)
            if len(seen) <= 120:
                assert uid == first[len(seen) - 1]
            elif len(ids) < 400:
                ids.append(uid)
                data.append(r["image"]["bytes"])
        if len(ids) == 400:
            break
    assert len(ids) == 400 and not set(ids) & (skip | set(first))
    return expected, ids, data


def report(values, difference):
    return {
        "methods": METHODS,
        "columns": COLUMNS,
        "means": interval(values),
        "oracle_differences": difference.sum(0).tolist(),
        "oracle_tokens": int(values.shape[0] * 4096),
        "prior_minus_candidate": {
            f"{METHODS[a]}_minus_{METHODS[b]}": interval(values[:, a] - values[:, b])
            for a, b in [(0, 2), (1, 2), (2, 3), (0, 3), (0, 4)]
        },
    }


def run():
    sha, ids, data = select()
    with ProcessPoolExecutor(
        3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = []
        for entry in pool.map(evaluate, data, chunksize=3):
            rows.append(entry)
            if len(rows) % 80 == 0:
                print(len(rows), flush=True)
    values, diff = map(np.stack, zip(*rows, strict=True))
    np.savez_compressed(
        ROOT / "hidden.npz",
        source=sha,
        ids=ids,
        methods=METHODS,
        columns=COLUMNS,
        values=values,
        differences=diff,
    )
    (ROOT / "hidden.json").write_text(json.dumps(report(values, diff), indent=1) + "\n")
    print(values.mean(0).round(4), diff.sum(0), flush=True)


if __name__ == "__main__":
    run()
