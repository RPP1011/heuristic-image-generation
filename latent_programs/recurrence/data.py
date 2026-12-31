"""A disjoint evaluation shard, with only ID and RGB requested from Parquet."""

import json
from pathlib import Path

CACHE = Path("cache/recurrence")
ROOT = Path("run/recurrence")
FIXED = ROOT / "fixed"
SHARD = 13
EARLIER = (
    "contours",
    "affinity",
    "gestures",
    "seams",
    "referents",
    "backdrops",
    "layout",
)


def stage():
    from knowledge.fetch import get

    path = get(
        f"shard{SHARD:02}.parquet",
        Path("shards.txt").read_text().splitlines()[SHARD],
        768 * 1024**2,
    )
    previews(path, CACHE, ROOT, EARLIER)


def previews(path, cache, root, earlier):
    import cv2
    import numpy as np
    import orjson
    import pyarrow.parquet as pq

    from contours.stage import narratives
    from contours.support import preview
    from knowledge.fetch import digest
    from quality.data import sources

    blocked = sources()
    for name in earlier:
        blocked.update(
            json.loads(Path("run", name, "split.json").read_text())["test_ids"]
        )
    root.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    ids = set()
    for batch in pq.ParquetFile(path).iter_batches(48, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            k = str(row["image_id"])
            assert k not in ids and k not in blocked
            ids.add(k)
            rgb = cv2.imdecode(
                np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR
            )
            assert cv2.imwrite(str(cache / (k + ".png")), preview(rgb))
    speech = cache / "test.json"
    rows = narratives(ids)
    speech.write_bytes(orjson.dumps(dict(sorted(rows.items()))))
    split = {
        "test_ids": sorted(ids),
        "shard": digest(path),
        "narrations": digest(speech),
        "narrated": len(rows),
    }
    (root / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    print(len(ids), len(rows))


if __name__ == "__main__":
    stage()
