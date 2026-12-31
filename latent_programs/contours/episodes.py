"""Recover term-specific utterances without loading the evaluation shard."""

from collections import defaultdict

import orjson

from quality.data import targets

from .stage import CACHE
from .timing import events


def episodes(phase):
    spec = targets()
    words = set(spec["words"])
    teacher = {k: w for w, ids in spec["lessons"].items() for k in ids}
    base = phase == "fit"
    assert base or phase == "lessons"
    rows = orjson.loads((CACHE / (phase + ".json")).read_bytes())
    assert set(rows) == (set(spec["train"]) if base else set(teacher))
    result = defaultdict(list)
    for uid, record in rows.items():
        for event in events(record, words if base else {teacher[uid]}):
            result[event[0]].append((uid, event))
    assert set(result) == (words if base else set(spec["lessons"]))
    if not base:
        assert all(len(v) == 8 for v in result.values())
    return result
