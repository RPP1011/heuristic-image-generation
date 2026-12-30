"""Create 128px arrays and aligned narration points. Never read category labels."""

import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path("data")
CACHE = Path("cache")


def resize(stream, mode="RGB"):
    with Image.open(stream) as im:
        if mode == "edit":
            # MagicBrush stores a photo with a transparent cutout. RGB is not a mask.
            alpha = im.getchannel("A")
            return 255 - np.asarray(alpha.resize((128, 128), Image.Resampling.BOX))
        return np.asarray(im.convert(mode).resize((128, 128), Image.Resampling.BOX))


def parquet(path):
    import pyarrow.parquet as pq

    edit = path.name.startswith("edit")
    columns = (
        ["img_id", "turn_index", "instruction", "source_img", "target_img", "mask_img"]
        if edit
        else ["image_id", "image"]
    )
    records = []
    for batch in pq.ParquetFile(path).iter_batches(32, columns=columns):
        for r in batch.to_pylist():

            def read(k, mode="RGB", r=r):
                return resize(io.BytesIO(r[k]["bytes"]), mode)

            if edit:
                records.append(
                    (
                        int(r["img_id"]),
                        r["turn_index"],
                        r["instruction"],
                        read("source_img"),
                        read("target_img"),
                        read("mask_img", "edit"),
                    )
                )
            else:
                records.append((int(r["image_id"]), read("image")))
    names = ["id", "turn", "text", "x", "y", "mask"] if edit else ["id", "x"]
    return dict(zip(names, zip(*records)))


def docci(path):
    captions = {}
    for line in (DATA / "docci_descriptions.jsonlines").open():
        row = json.loads(line)
        if row["split"] == "train" and row["example_id"].startswith("train_"):
            captions[row["image_file"]] = row["description"]
    x, ids, texts = [], [], []
    with tarfile.open(path, "r|gz") as archive:
        for f in archive:
            name = Path(f.name).name
            if name in captions:
                x.append(resize(archive.extractfile(f)))
                ids.append(int(name.split("_")[1].split(".")[0]))
                texts.append(captions[name])
    assert len(x) == len(captions) == 9647
    return {"x": x, "id": ids, "text": texts}


def traces(path, out):
    with out.open("w") as writer, path.open() as reader:
        for line in reader:
            r = json.loads(line)
            points = [(p["t"], p["x"], p["y"]) for tr in r["traces"] for p in tr]
            if not points:
                continue
            t, x, y = np.array(sorted(points)).T
            words = r["timed_caption"]
            mid = np.array([(w["start_time"] + w["end_time"]) / 2 for w in words])
            # Only use actual pointer samples within half a second of a word.
            idx = np.searchsorted(t, mid)
            left, right = np.maximum(idx - 1, 0), np.minimum(idx, len(t) - 1)
            best = np.where(mid - t[left] <= t[right] - mid, left, right)
            data = [
                (w["utterance"], round(x[i], 4), round(y[i], 4))
                for w, i, m in zip(words, best, mid)
                if abs(t[i] - m) <= 0.5 and 0 <= x[i] < 1 and 0 <= y[i] < 1
            ]
            print(json.dumps([int(r["image_id"]), data]), file=writer)


def prepare(path):
    out = CACHE / (path.stem + (".jsonl" if path.suffix == ".jsonl" else ".npz"))
    if out.exists():
        return
    tmp = out.with_suffix(".part")
    if path.suffix == ".jsonl":
        traces(path, tmp)
    else:
        arrays = parquet(path) if path.suffix == ".parquet" else docci(path)
        with tmp.open("wb") as writer:
            np.savez(writer, **arrays)
    tmp.replace(out)
    print(out, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    files = sorted(
        f for f in DATA.iterdir() if f.suffix in (".parquet", ".gz", ".jsonl")
    )
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(prepare, sorted(files, key=lambda f: f.name[-10:])))
