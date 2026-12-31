"""Read licensed training images without using any object annotation or caption."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP

ROOT = Path("cache/scenery")


def extract():
    import pyarrow.parquet as pq

    photos = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")["images"]
    allowed = {r["id"] for r in photos if r["license"] in (4, 7, 9, 10)}
    book = np.load("run/book.npy")
    ids = []
    matrices = []
    for index in range(40):
        source = pq.ParquetFile(f"data/coco{index:02d}.parquet")
        for batch in source.iter_batches(96, columns=["image_id", "image"]):
            items = []
            for k, i in enumerate(batch.column("image_id").to_pylist()):
                if i not in allowed:
                    continue
                with Image.open(
                    io.BytesIO(batch.column("image")[k].as_py()["bytes"])
                ) as im:
                    im.draft("RGB", (128, 128))
                    items.append(
                        np.asarray(
                            im.convert("RGB").resize(
                                (128, 128), Image.Resampling.LANCZOS
                            )
                        )
                    )
                ids.append(i)
            if items:
                matrices.append(encode(np.stack(items), book))
        print(index, len(ids), flush=True)
    assert len(ids) == len(set(ids))
    order = np.argsort(ids)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(
        ROOT / "samples.npz",
        ids=np.array(ids)[order],
        grids=np.concatenate(matrices)[order],
    )


if __name__ == "__main__":
    extract()
