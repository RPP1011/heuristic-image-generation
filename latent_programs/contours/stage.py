"""Stage timed pointer data. Keep only original source IDs and a disjoint evaluation shard."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import orjson
import pyarrow.parquet as pq

from knowledge.fetch import ROOT, digest, get
from knowledge.narratives import source as input_stream
from quality.data import sources, targets

CACHE = Path("cache/contours")
OUT = Path("run/contours")
TEST = ROOT / "shard06.parquet"


def narratives(ids):
    seen = defaultdict(list)
    for f in range(4):
        with input_stream(ROOT / f"ln{f}.jsonl") as stream:
            for line in stream:
                match = re.search(rb'"image_id"\s*:\s*"?(\d+)', line[:256])
                if not match or match[1].decode() not in ids:
                    continue
                record = orjson.loads(line)
                text = [
                    [
                        t["utterance"].lower(),
                        round(1000 * t["start_time"]),
                        round(1000 * t["end_time"]),
                    ]
                    for t in record["timed_caption"]
                ]
                paths = [
                    [
                        [
                            round(p["t"] * 1000),
                            round(4095 * p["x"]),
                            round(4095 * p["y"]),
                        ]
                        for p in path
                        if 0 <= p["x"] < 1 and 0 <= p["y"] < 1
                    ]
                    for path in record["traces"]
                ]
                seen[str(record["image_id"])].append([text, paths])
        print(f, len(seen), flush=True)
    return seen


def stage():
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    get(TEST.name, Path("shards.txt").read_text().splitlines()[6], 768 * 1024**2)
    train = sources()
    held = set()
    for batch in pq.ParquetFile(TEST).iter_batches(40, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            key = str(row["image_id"])
            assert key not in held and key not in train
            held.add(key)
            (CACHE / (key + ".jpg")).write_bytes(row["image"]["bytes"])
    seen = narratives(train | held)
    assert set(seen) >= train
    folders = {
        "fit": set(targets()["train"]),
        "lessons": train - set(targets()["train"]),
        "test": held,
    }
    summary = {
        "shard": digest(TEST),
        "protocol_source": digest(Path("run/discovery/challenge.json")),
    }
    for name, which in folders.items():
        records = {k: seen[k] for k in sorted(which) if k in seen}
        data = orjson.dumps(records)
        (CACHE / (name + ".json")).write_bytes(data)
        summary[name] = {"n": len(records), "hash": hashlib.sha256(data).hexdigest()}
    summary["test_ids"] = sorted(held)
    (OUT / "split.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({k: summary[k] for k in folders})


if __name__ == "__main__":
    stage()
