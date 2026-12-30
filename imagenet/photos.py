"""Decode exactly matched full-size image bytes. Bucket by aspect ratio."""

import cv2, io, time
import numpy as np
from PIL import Image
from source import file, order, split, shards
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

cv2.setNumThreads(1)


def read(i, sel=None):
    while not file(i).exists():
        time.sleep(1)
    pf = pq.ParquetFile(file(i))
    start = 0
    for b in pf.iter_batches(256, columns=["image", "label"], use_threads=False):
        raw = b.column(0).field("bytes")
        for j, y in enumerate(b.column(1).to_numpy()):
            if sel is None or start + j in sel:
                yield start + j, raw[j].as_py(), int(y)
        start += len(b)
    assert start == shards[i][1]


def decode(buf):
    im = cv2.imdecode(
        np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if im is None:
        im = np.array(Image.open(io.BytesIO(buf)).convert("RGB"))[:, :, ::-1]
    return im


def geometry(h, w, s):
    a = min(h, w)
    b = min(9, max(h, w) * 6 // a)
    H, W = (a, a * b // 6) if w >= h else (a * b // 6, a)
    shape = (s, s * b // 6) if w >= h else (s * b // 6, s)
    return (h - H) // 2, (w - W) // 2, H, W, shape


def rectangle(im, s):
    h, w = im.shape[:2]
    y, x, H, W, (r, c) = geometry(h, w, s)
    return cv2.resize(
        im[y : y + H, x : x + W],
        (c, r),
        interpolation=cv2.INTER_LINEAR if min(h, w) < s else cv2.INTER_AREA,
    )[:, :, ::-1]


def crop(i):
    p = split(i)[0][:106]
    look = {v: j for j, v in enumerate(p)}
    buf = np.empty((len(p), 288, 288, 3), np.uint8)
    for j, raw, y in read(i, look):
        im = decode(raw)
        h, w = im.shape[:2]
        s = min(h, w)
        r = (h - s) // 2
        c = (w - s) // 2
        buf[look[j]] = cv2.resize(
            im[r : r + s, c : c + s], (288, 288), interpolation=cv2.INTER_AREA
        )[:, :, ::-1]
    a = np.load("sample.npy", mmap_mode="r+")
    a[order.index(i)] = buf
    return i


if __name__ == "__main__":
    np.lib.format.open_memmap("sample.npy", "w+", np.uint8, (310, 106, 288, 288, 3))
    with ProcessPoolExecutor(8) as pool:
        for j, i in enumerate(pool.map(crop, order)):
            if j % 10 == 9:
                print(int(time.time()), j + 1, flush=True)
    print("done")
