"""Read only IDs and RGB data for the previously frozen narration splits."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from discovery.corpus import CACHE as SPEECH
from discovery.corpus import OUT as BASE
from discovery.learn import observations
from knowledge.fetch import ROOT, digest, get

CACHE = Path("cache/quality")
OUT = Path("run/quality")


def targets():
    return json.loads((BASE / "challenge.json").read_text())


def sources():
    spec = targets()
    base = set(spec["train"])
    added = {k for group in spec["lessons"].values() for k in group}
    assert len(added) == 128 and not base & added
    return base | added


def stage():
    import pyarrow.parquet as pq

    ids = sources()
    CACHE.mkdir(exist_ok=True, parents=True)
    urls = Path("shards.txt").read_text().splitlines()
    coverage = {}
    for i in range(6):
        src = get(f"shard{i:02}.parquet", urls[i], max_bytes=768 * 1024**2)
        sha = digest(src)
        assert sha == str(np.load(ROOT / f"coco{i:02}.npz")["sha"])
        saved = 0
        for batch in pq.ParquetFile(src).iter_batches(
            48, columns=["image_id", "image"]
        ):
            for row in batch.to_pylist():
                uid = str(int(row["image_id"]))
                if uid in ids:
                    path = CACHE / (uid + ".jpg")
                    data = row["image"]["bytes"]
                    with Image.open(io.BytesIO(data)) as im:
                        coverage[uid] = [i, *im.size, hashlib.sha256(data).hexdigest()]
                    path.write_bytes(data)
                    saved += 1
        print(i, saved, flush=True)
    assert set(coverage) == ids
    (CACHE / "photos.json").write_text(json.dumps(coverage, sort_keys=True))


def episodes():
    import orjson

    spec = targets()
    assert digest(SPEECH / "speech.json") == spec["speech_sha"]
    speech = orjson.loads((SPEECH / "speech.json").read_bytes())
    base = defaultdict(list)
    for uid in spec["train"]:
        for w, score, x, y in observations(speech[uid]):
            base[w].append((float(score), uid, x, y))
    novel = defaultdict(list)
    for w, ids in spec["lessons"].items():
        assert w not in base
        for uid in ids:
            for name, score, x, y in observations(speech[uid]):
                if name == w:
                    novel[w].append((float(score), uid, x, y))
        assert len(novel[w]) == 8
    return base, novel


if __name__ == "__main__":
    stage()
