"""Use only image IDs for the held-out split. Never open test pixels or classes here."""

from pathlib import Path

ROOT = Path("run/profiles")
SHAPE = ROOT / "shape"
CACHE = Path("cache/profiles")
SHARD = 15


def stage():
    import json

    import pyarrow.parquet as pq

    from knowledge.fetch import digest, get
    from quality.data import sources
    from recurrence.data import EARLIER

    path = get(
        "shard15.parquet",
        Path("shards.txt").read_text().splitlines()[SHARD],
        768 * 1024**2,
    )
    ids = [
        str(v)
        for v in pq.read_table(path, columns=["image_id"])["image_id"].to_pylist()
    ]
    blocked = sources()
    for k in (*EARLIER, "recurrence", "extent"):
        blocked.update(
            json.loads(Path("run", k, "split.json").read_bytes())["test_ids"]
        )
    assert len(ids) == len(set(ids)) and not (blocked & set(ids))
    ROOT.mkdir(exist_ok=True)
    (ROOT / "split.json").write_text(
        json.dumps(
            {"shard": SHARD, "sha256": digest(path), "test_ids": sorted(ids)}, indent=1
        )
        + "\n"
    )
    print(len(ids), len(blocked))


if __name__ == "__main__":
    stage()
