"""Read 96 public Quick, Draw! records per new concept. Only records 1–48 train."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from partfirst import fetch

CACHE = Path("cache/vocab_sketch")
OUT = Path("run/vocab_sketch")
WORDS = [
    "spoon",
    "knife",
    "screwdriver",
    "saw",
    "train",
    "truck",
    "tractor",
    "skateboard",
    "violin",
    "trumpet",
    "drums",
    "light bulb",
    "rabbit",
    "pig",
    "snake",
    "whale",
    "lobster",
    "bench",
    "bed",
    "toothbrush",
]
assert not set(WORDS) & set(fetch.FRESH + fetch.DEVELOPMENT)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, digests = {}, {}
    with patch.object(fetch, "CACHE", CACHE), ThreadPoolExecutor(4) as pool:
        for noun, examples, sha in pool.map(fetch.get, WORDS):
            rows[noun] = examples
            digests[noun] = sha
            print(
                noun,
                len(examples),
                (CACHE / (noun + ".ndjson")).stat().st_size,
                flush=True,
            )
    manifest = {
        "source": fetch.BASE,
        "words": WORDS,
        "train": [0, 48],
        "test": [48, 96],
        "sha256": digests,
    }
    dest = OUT / "sources.json"
    if dest.exists() and json.loads(dest.read_bytes()) != manifest:
        raise ValueError("Source prefixes changed")
    dest.write_text(json.dumps(manifest, indent=2) + "\n")
    for filename, start in [("train", 0), ("test", 48)]:
        (CACHE / (filename + ".json")).write_text(
            json.dumps({k: v[start : start + 48] for k, v in rows.items()})
        )


if __name__ == "__main__":
    main()
