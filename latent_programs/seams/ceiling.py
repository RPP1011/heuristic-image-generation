"""Read the exact same quantized program both ways on unseen photographs."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from discovery.geometry import raster, readout
from discovery.hidden import interval
from knowledge.fetch import digest
from quality.ceiling import program
from quality.data import OUT, sources
from quality.report import LABELS, features

from .direct import ROOT


def measure(content):
    cv2.setNumThreads(1)
    im = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    h, w = im.shape[:2]
    s = min(h, w)
    x, y = (w - s) // 2, (h - s) // 2
    target = cv2.resize(
        im[y : y + s, x : x + s], (256, 256), interpolation=cv2.INTER_AREA
    )
    raw = raster(program(target, 192))
    values = []
    for mode in [None, "rgb8"]:
        decoded = readout(raw, mode)
        values.append([cv2.PSNR(target, decoded), *features(decoded)])
    return values, features(target)


def main():
    shard = next(Path("cache/knowledge").glob("val-00001-of-00002-*.parquet"))
    sha = digest(shard)
    assert sha == json.loads((OUT / "ceiling.json").read_text())["sha256"]
    taken = sources()
    for name in ["ceiling", "validation", "filter/reconstruction"]:
        taken.update(np.load(OUT / (name + ".npz"))["ids"].tolist())
    pics = {}
    for batch in pq.ParquetFile(shard).iter_batches(24, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            uid = str(row["image_id"])
            if uid not in taken:
                pics[uid] = row["image"]["bytes"]
                if len(pics) == 120:
                    break
        if len(pics) == 120:
            break
    assert len(pics) == 120
    with ProcessPoolExecutor(max_workers=3) as pool:
        x, y = map(np.stack, zip(*pool.map(measure, pics.values()), strict=True))
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "ceiling.npz", ids=list(pics), values=x, target=y)
    result = {
        "shard": sha,
        "columns": ["psnr", *LABELS],
        "target_without_psnr": interval(y),
        "codec": interval(x[:, 0]),
        "direct": interval(x[:, 1]),
        "gain": interval(x[:, 1] - x[:, 0]),
    }
    (ROOT / "ceiling.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()
