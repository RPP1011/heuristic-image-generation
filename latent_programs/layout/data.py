"""Freeze the new test IDs. Only the ID column is required here."""

import json
from pathlib import Path

ROOT = Path("run/layout")
CACHE = Path("cache/layout")


def stage():
    import pyarrow.parquet as pq

    from knowledge.fetch import digest, get
    from quality.data import sources

    blocked = sources()
    for stage in [
        "contours",
        "affinity",
        "gestures",
        "seams",
        "referents",
        "backdrops",
    ]:
        blocked.update(
            json.loads(Path("run", stage, "split.json").read_text())["test_ids"]
        )
    path = get(
        "shard12.parquet",
        Path("shards.txt").read_text().splitlines()[12],
        768 * 1024**2,
    )
    ids = sorted(
        map(str, pq.read_table(path, columns=["image_id"]).column(0).to_pylist())
    )
    assert len(ids) == len(set(ids)) and blocked.isdisjoint(ids)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "split.json").write_text(
        json.dumps({"shard": digest(path), "test_ids": ids}, indent=1) + "\n"
    )
    print(len(ids))


if __name__ == "__main__":
    stage()
