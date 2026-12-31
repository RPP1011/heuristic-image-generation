"""Recover held-out RGB using the exact resizing path of scenery.extract."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode, heldout

ROOT = Path("cache/branches")


def main():
    import pyarrow.parquet as pq

    src = np.load("cache/scenery/samples.npz")
    keep = heldout(src["ids"])
    ids = src["ids"][keep]
    grids = src["grids"][keep]
    positions = {int(k): i for i, k in enumerate(ids)}
    rgb = np.empty((len(ids), 128, 128, 3), np.uint8)
    for index in range(40):
        shard = pq.ParquetFile(f"data/coco{index:02d}.parquet")
        for batch in shard.iter_batches(128, columns=["image_id", "image"]):
            for k, i in enumerate(batch.column("image_id").to_pylist()):
                if i in positions:
                    with Image.open(
                        io.BytesIO(batch.column("image")[k].as_py()["bytes"])
                    ) as im:
                        im.draft("RGB", (128, 128))
                        rgb[positions.pop(i)] = np.asarray(
                            im.convert("RGB").resize(
                                (128, 128), Image.Resampling.LANCZOS
                            )
                        )
        print(index, len(positions), "remaining", flush=True)
    assert not positions
    book = np.load("run/book.npy")
    for i in range(0, len(ids), 32):
        assert np.array_equal(encode(rgb[i : i + 32], book), grids[i : i + 32])
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(ROOT / "raw.npz", ids=ids, rgb=rgb)
    idx = np.random.default_rng(19804).choice(len(ids), 36, replace=False)
    np.savez_compressed(
        ROOT / "display.npz", ids=ids[idx], rgb=rgb[idx], grids=grids[idx]
    )
    print(len(ids), "all grids reproduced", flush=True)


if __name__ == "__main__":
    main()
