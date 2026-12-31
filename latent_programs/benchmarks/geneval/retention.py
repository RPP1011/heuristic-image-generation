"""Separate image-codec diagnostic. It is never part of the prompt benchmark."""

import io
import json

import numpy as np
from generate import ROOT
from PIL import Image

from codec import encode, render
from prepare import DATA, resize
from validation_grids import BASE, FILES, fetch


def prepare():
    import pyarrow.parquet as pq

    DATA.mkdir(exist_ok=True)
    fetch((FILES[0], BASE + FILES[0]))
    names = (ROOT / "geneval/evaluation/object_names.txt").read_text().splitlines()
    shard = pq.ParquetFile(DATA / FILES[0])
    rows = next(
        shard.iter_batches(96, columns=["image", "objects", "image_id"])
    ).to_pylist()
    book = np.load(ROOT / "run/book.npy")
    assert len(rows) == 96 and len(names) == 80 and names[21] == "bear"
    for row in rows:
        objects = row["objects"]
        label = names[objects["category"][np.argmax(objects["area"])]]
        rgb = resize(io.BytesIO(row["image"]["bytes"]))
        rec = render(encode(rgb[None], book), book)[0].round().astype("uint8")
        path = ROOT / "cache/retention" / str(row["image_id"])
        (path / "samples").mkdir(parents=True, exist_ok=True)
        record = {
            "tag": "single_object",
            "prompt": f"a photo of a {label}",
            "include": [{"class": label, "count": 1}],
        }
        (path / "metadata.jsonl").write_text(json.dumps(record) + "\n")
        Image.fromarray(rgb).save(path / "samples/0000.png")
        Image.fromarray(rec).save(path / "samples/0001.png")


if __name__ == "__main__":
    prepare()
