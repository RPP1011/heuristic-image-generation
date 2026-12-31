"""Stage the one-time test from a pinned public RGB archive without persisting Parquet."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("run/patchvote")
CACHE = Path("cache/patchvote")
SHARD = 17
PANEL = "patchvote"


def stage():
    import cv2
    import numpy as np
    import orjson
    import pyarrow as pa
    import pyarrow.parquet as pq

    from contours.stage import narratives
    from contours.support import preview
    from quality.data import sources
    from recurrence.data import EARLIER

    CACHE.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    blocked = sources()
    for name in (*EARLIER, "recurrence", "extent", "profiles", "coherence"):
        blocked.update(
            json.loads(Path("run", name, "split.json").read_bytes())["test_ids"]
        )
    url = Path("shards.txt").read_text().splitlines()[SHARD]
    assert url.startswith(
        "https://huggingface.co/datasets/detection-datasets/coco/resolve/"
    )
    response = subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "15",
            "--max-time",
            "420",
            "--max-filesize",
            str(600 * 1024**2),
            url,
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    payload = response.stdout
    sha = hashlib.sha256(payload).hexdigest()
    print("RGB source", len(payload), sha, flush=True)
    rows = pq.ParquetFile(pa.BufferReader(payload))
    ids = set()
    cv2.setNumThreads(1)
    for batch in rows.iter_batches(32, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            key = str(row["image_id"])
            assert key.isdecimal() and key not in ids and key not in blocked
            ids.add(key)
            rgb = cv2.imdecode(
                np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR
            )
            assert cv2.imwrite(str(CACHE / (key + ".png")), preview(rgb))
    del response, payload, rows
    speech = narratives(ids)
    raw = orjson.dumps(dict(sorted(speech.items())))
    (CACHE / "test.json").write_bytes(raw)
    split = {
        "url": url,
        "shard": sha,
        "test_ids": sorted(ids),
        "narrations": hashlib.sha256(raw).hexdigest(),
        "narrated": len(speech),
    }
    (ROOT / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    print(len(ids), len(speech), flush=True)


if __name__ == "__main__":
    stage()
