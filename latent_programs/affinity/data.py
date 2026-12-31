"""Only the disjoint test uses these images. Training frames contain RGB only."""

import json
from pathlib import Path

import orjson
import pyarrow.parquet as pq

from contours.stage import narratives
from knowledge.fetch import ROOT, digest, get, selected_videos, video_split
from quality.data import sources

CACHE = Path("cache/affinity")
OUT = Path("run/affinity")


def video_sources():
    clips = selected_videos(32)
    train, test = video_split()
    videos = {}
    for phase, allowed in [("fit", train), ("test", test)]:
        group = {}
        for k in sorted(clips.keys() & allowed):
            paths = [ROOT / "ovis" / k / (tag + ".npy") for tag in clips[k]]
            group[k] = [str(p) for p in paths if p.exists()]
        assert len(group) == 32
        videos[phase] = group
    return videos


def stage():
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    video = video_sources()
    prior = set(json.loads(Path("run/contours/split.json").read_text())["test_ids"])
    test = get(
        "shard07.parquet", Path("shards.txt").read_text().splitlines()[7], 768 * 1024**2
    )
    held = set()
    for batch in pq.ParquetFile(test).iter_batches(48, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            uid = str(row["image_id"])
            assert uid not in held
            held.add(uid)
            (CACHE / (uid + ".jpg")).write_bytes(row["image"]["bytes"])
    assert not held & (prior | sources())
    seen = narratives(held)
    data = CACHE / "test.json"
    data.write_bytes(orjson.dumps(dict(sorted(seen.items()))))
    doc = {
        "clips": video,
        "test_ids": sorted(held),
        "shard": digest(test),
        "speech": digest(data),
        "narrated": len(seen),
    }
    (OUT / "split.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(len(held), len(seen), flush=True)


if __name__ == "__main__":
    stage()
