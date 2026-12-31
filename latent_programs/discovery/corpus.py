"""Compact speech and pointing evidence. Keep every aligned word, no object labels."""

import functools
import json
import operator
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CACHE = Path("cache/discovery")
OUT = Path("run/discovery")
HOLD = [
    "bridge",
    "camera",
    "fence",
    "flower",
    "guitar",
    "hat",
    "helmet",
    "lamp",
    "mountain",
    "phone",
    "plate",
    "racket",
    "river",
    "shoe",
    "tower",
    "tree",
]


def extract():
    import orjson

    from knowledge.observations import aligned

    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    from concepts.data import external_ids
    from knowledge.fetch import ROOT, records
    from knowledge.narratives import source as input_stream

    words = set()
    for k in ("fit", "revision"):
        with np.load("cache/concepts/" + k + ".npz") as data:
            words.update(u.split("/")[1] for u in data["source"])
    import hashlib

    fresh = (
        {e["image_id"] for e in records("open96.jsonl")}
        - {e["image_id"] for e in records("open.jsonl")}
        - set(external_ids())
    )
    keys = sorted(
        fresh, key=lambda k: hashlib.sha256(("fresh/" + k).encode()).hexdigest()
    )[:400]
    (OUT / "open-ids.txt").write_text("\n".join(keys) + "\n")
    sources = defaultdict(list)
    for i in range(4):
        with input_stream(ROOT / f"ln{i}.jsonl") as f:
            for line in f:
                # Parse IDs first so irrelevant long pointer trajectories stay on disk.
                m = re.search(rb'"image_id"\s*:\s*"?(\d+)', line[:256])
                if not m or m[1].decode() not in words:
                    continue
                row = orjson.loads(line)
                raw = re.findall("[a-z]{2,}", row["caption"].lower())
                tokens = [
                    [w, x, y, n]
                    for _, ws, _, x, y, n, _ in aligned(row, False)
                    for w in ws
                ]
                sources[str(row["image_id"])].append([raw, tokens])
        print(i, len(sources), flush=True)
    assert set(sources) == words
    (CACHE / "speech.json").write_bytes(orjson.dumps(dict(sorted(sources.items()))))


def split():
    import hashlib
    from collections import Counter

    import orjson

    s = orjson.loads((CACHE / "speech.json").read_bytes())
    held = {
        w
        for t in HOLD + ["telephone", "smartphone", "racquet", "sneaker"]
        for w in (t, t + "s", t + "es")
    }
    train = {}
    eligible = defaultdict(list)
    support = defaultdict(set)
    for uid, rows in s.items():
        raw = {t for w, _ in rows for t in w}
        for w in raw:
            support[w].add(uid)
        tokens = {item[0] for _, tr in rows for item in tr}
        if raw & held or tokens & held:
            for w in tokens & set(HOLD):
                if (raw | tokens) & held == {w}:
                    eligible[w].append(uid)
        else:
            train[uid] = rows
    key = lambda k: hashlib.sha256(("lesson/" + k).encode()).hexdigest()
    lessons = {w: sorted(eligible[w], key=key)[:8] for w in HOLD}
    cnt = Counter(
        w for u, rows in train.items() for w in {t[0] for _, tr in rows for t in tr}
    )
    words = json.loads(Path("run/assemblies/prompts.json").read_text())["words"]
    print(
        "train photos",
        len(train),
        "min support",
        sorted((cnt[w], w) for w in words)[:9],
    )
    print("lessons", [(w, len(eligible[w])) for w in HOLD])
    assert all(len(v) == 8 for v in lessons.values())
    assert len(set(functools.reduce(operator.iadd, lessons.values(), []))) == 128
    print(
        "eligible pairs",
        sum(
            1
            for i, w in enumerate(words)
            for v in words[:i]
            if not support[w] & support[v]
        ),
    )
    return train, lessons, support


def gestures():
    import orjson

    s = orjson.loads((CACHE / "speech.json").read_bytes())
    train = json.loads((OUT / "challenge.json").read_text())["train"]
    d = defaultdict(list)
    for u in train:
        for _, tr in s[u]:
            for i, (w, x, y, n) in enumerate(tr):
                if w in [
                    "left",
                    "right",
                    "above",
                    "below",
                    "behind",
                    "under",
                    "over",
                    "beside",
                    "top",
                    "bottom",
                ]:
                    _, a, b, _ = tr[max(i - 2, 0)]
                    d[w].append([x, y, x - a, y - b])
    (OUT / "gestures.json").write_bytes(orjson.dumps(dict(d)))


if __name__ == "__main__":
    extract()
    split()
