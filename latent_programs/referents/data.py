"""Stage only RGB, gestures and timed speech on disjoint photos."""

import json
from pathlib import Path

CACHE = Path("cache/referents")
OUT = Path("run/referents")


def stage():
    import orjson
    import pyarrow.parquet as pq

    from contours.stage import narratives
    from knowledge.fetch import digest, get
    from quality.data import sources

    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    blocked = sources()
    for path in [
        "run/contours/split.json",
        "run/affinity/split.json",
        "run/gestures/split.json",
        "run/seams/split.json",
    ]:
        blocked |= set(json.loads(Path(path).read_text())["test_ids"])
    path = get(
        "shard10.parquet",
        Path("shards.txt").read_text().splitlines()[10],
        768 * 1024**2,
    )
    ids = set()
    for batch in pq.ParquetFile(path).iter_batches(48, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            k = str(row["image_id"])
            assert k not in ids and k not in blocked
            ids.add(k)
            (CACHE / (k + ".jpg")).write_bytes(row["image"]["bytes"])
    test = CACHE / "test.json"
    rows = narratives(ids)
    test.write_bytes(orjson.dumps(dict(sorted(rows.items()))))
    doc = {
        "test_ids": sorted(ids),
        "narrated": len(rows),
        "shard": digest(path),
        "speech": digest(test),
    }
    (OUT / "split.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(len(ids), len(rows))


if __name__ == "__main__":
    stage()
