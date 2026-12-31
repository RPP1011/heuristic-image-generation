"""Stage disjoint validation examples without changing the first pilot cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from codec import encode
from knowledge.fetch import LN, ROOT, digest, frame, get, pixels, records, subset

CACHE = Path("cache/concepts")
SIZE = 1536
FILES = [
    "val-00000-of-00002-c4f2e391ee4aba11.parquet",
    "val-00001-of-00002-7af5414a3b178949.parquet",
]
VAL = "coco_val_localized_narratives.jsonl"
OPEN = "open96.jsonl"


def validation():
    import pyarrow.parquet as pq

    get(VAL, LN + VAL, 360_000_000)
    book = np.load("run/book.npy")
    for i, name in enumerate(FILES):
        dest = CACHE / f"val{i}.npz"
        if dest.exists():
            continue
        url = Path("shards.txt").read_text().splitlines()[0].rsplit("/", 1)[0]
        src = get(name, url + "/" + name, 410_000_000)
        ids, grids = [], []
        for batch in pq.ParquetFile(src).iter_batches(
            48, columns=["image_id", "image"]
        ):
            rows = batch.to_pylist()
            ids.extend(int(x["image_id"]) for x in rows)
            grids.append(
                encode(np.stack([pixels(x["image"]["bytes"]) for x in rows]), book)
            )
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(
                f,
                ids=ids,
                grids=np.concatenate(grids),
                sha=digest(src),
                book=digest(Path("run/book.npy")),
            )
        tmp.replace(dest)
        print(dest, len(ids), flush=True)


def external_ids():
    previous = {e["image_id"] for e in records("open.jsonl")}
    return subset(
        (e["image_id"] for e in records(OPEN) if e["image_id"] not in previous), SIZE
    )


def external(only_ids=False):
    get(
        OPEN,
        LN + "open_images_validation_localized_narratives.jsonl",
        96 * 1024**2,
        prefix=True,
    )
    ids = external_ids()
    if len(ids) != SIZE:
        raise ValueError("insufficient fresh Open Images examples")
    (CACHE / "open-ids.txt").write_text("\n".join(ids))
    if only_ids:
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            (
                f"open/{i}",
                f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg",
            )
            for i in ids
        ]
        missing = [job for job in jobs if not (ROOT / (job[0] + ".npy")).exists()]
        for start in range(0, len(missing), 12):
            batch = missing[start : start + 12]
            list(pool.map(frame, batch))
            if len(batch) >= 6 and not any(
                (ROOT / (name + ".npy")).exists() for name, _ in batch
            ):
                raise OSError("no successful downloads in batch, retry later")
            if start % 120 == 0:
                print(start + len(batch), "of", len(missing), flush=True)
    print("available", sum((ROOT / f"open/{i}.npy").is_file() for i in ids))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["validation", "external", "ids"])
    dataset = p.parse_args().dataset
    if dataset in ("ids", "external"):
        external(dataset == "ids")
    else:
        validation()
