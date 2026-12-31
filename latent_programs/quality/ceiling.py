"""Diagnostic only. Nothing in the generator imports this module."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from codec import encode, render
from discovery.geometry import basis, body, component, decode, scene
from discovery.hidden import interval
from discovery.learn import quantize

from .data import BASE, OUT, sources
from .report import LABELS, features


def program(im, pixels):
    bank, _ = basis()
    low = cv2.resize(im, (pixels, pixels), interpolation=cv2.INTER_AREA)
    with np.load(BASE / "neighbors.npz") as w:
        links = w["part"].reshape(64, 8, 64)
    code = quantize(
        low.astype("f"), np.ones((pixels, pixels), "f"), links, bank.reshape(64, 16)
    )
    parts = []
    for y, x in np.ndindex(code.shape[:2]):
        row = code[y, x]
        parts.append(
            component(
                row[0],
                4 * x + 2 - pixels // 2,
                4 * y + 2 - pixels // 2,
                4,
                4,
                0,
                row[1:4],
                row[4:7],
            )
        )
    group = body(128, 128, parts)
    group.update(
        join=True,
        width=int(np.ceil(25600 / pixels)),
        height=int(np.ceil(25600 / pixels)),
    )
    return scene([group], 256)


def surface(im, pixels):
    return decode(program(im, pixels))


def measure(content):
    cv2.setNumThreads(1)
    rgb = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    h, w = rgb.shape[:2]
    side = min(h, w)
    x, y = (w - side) // 2, (h - side) // 2
    im = cv2.resize(
        rgb[y : y + side, x : x + side], (256, 256), interpolation=cv2.INTER_AREA
    )
    _, book = basis()
    simple = render(encode(im[None], book), book)[0].round().astype("uint8")
    pred = [surface(im, i) for i in (96, 192, 256)] + [simple]
    return np.stack([features(x) for x in [im, *pred]]), [cv2.PSNR(im, x) for x in pred]


def main():
    import pyarrow.parquet as pq

    shard = next(Path("cache/knowledge").glob("val-00001-of-00002-*.parquet"))
    with shard.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    skip = sources() | set(np.load(OUT / "validation.npz")["ids"])
    ids = []
    rows = []
    for batch in pq.ParquetFile(shard).iter_batches(12, columns=["image_id", "image"]):
        for q in batch.to_pylist():
            uid = str(q["image_id"])
            if uid not in skip and len(ids) < 120:
                ids.append(uid)
                rows.append(q["image"]["bytes"])
        if len(ids) == 120:
            break
    assert len(set(ids)) == 120
    with ProcessPoolExecutor(max_workers=3) as pool:
        fs, p = map(np.stack, zip(*pool.map(measure, rows), strict=True))
    names = ["true", "motif96", "motif192", "motif256", "codec"]
    np.savez_compressed(
        OUT / "ceiling.npz", ids=ids, methods=names, fields=LABELS, stats=fs, psnr=p
    )
    report = {
        "n": len(ids),
        "sha256": sha,
        "fields": LABELS,
        "by_method": dict(zip(names, interval(fs), strict=True)),
        "psnr": dict(zip(names[1:], interval(p), strict=True)),
        "difference_from_true": dict(
            zip(names[1:], interval(fs[:, 1:] - fs[:, 0:1]), strict=True)
        ),
        "psnr_gain_over_96": dict(
            zip(names[2:], interval(p[:, 1:] - p[:, 0:1]), strict=True)
        ),
    }
    (OUT / "ceiling.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
