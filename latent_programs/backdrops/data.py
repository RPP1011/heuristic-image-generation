"""Stage RGB and IDs only for the held-out pyramid test."""

import json
from pathlib import Path

ROOT = Path("run/backdrops")
CACHE = Path("cache/backdrops")


def stage():
    import pyarrow.parquet as pq

    from knowledge.fetch import digest, get
    from quality.data import sources

    CACHE.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    blocked = sources()
    for name in ("contours", "affinity", "gestures", "seams", "referents"):
        blocked |= set(
            json.loads(Path("run", name, "split.json").read_text())["test_ids"]
        )
    path = get(
        "shard11.parquet",
        Path("shards.txt").read_text().splitlines()[11],
        768 * 1024**2,
    )
    ids = set()
    for batch in pq.ParquetFile(path).iter_batches(40, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            key = str(row["image_id"])
            assert key not in blocked and key not in ids
            ids.add(key)
            (CACHE / (key + ".jpg")).write_bytes(row["image"]["bytes"])
    (ROOT / "split.json").write_text(
        json.dumps({"shard": digest(path), "test_ids": sorted(ids)}, indent=1) + "\n"
    )
    print(len(ids))


if __name__ == "__main__":
    stage()
