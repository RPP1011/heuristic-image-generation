"""Train and append records to the installed pose bank, leaving existing bytes intact."""

import argparse
import hashlib
import json

import numpy as np

from partfirst import strokes
from posebank import install, learn, split
from posebank.pack import compile_bank

from . import detail
from .fetch import CACHE, OUT, WORDS


def combine(base, programs, motions):
    shapes = np.frombuffer(base, dtype="i1", offset=6, count=14 * base[4]).reshape(
        -1, 7, 2
    )
    extra, info = compile_bank(programs, motions, shared=shapes)
    offset = 6 + shapes.nbytes
    assert bytes(extra[6:offset]) == base[6:offset]
    assert len(set(programs)) == len(programs) == extra[5]
    joined = bytearray(base)
    joined[5] += extra[5]
    joined.extend(extra[offset:])
    assert joined[:5] == base[:5] and joined[6 : len(base)] == base[6:]
    records = list(install.records(joined))
    names = [chunk[1 : 1 + chunk[0]].decode() for _, chunk in records]
    assert len(set(names)) == len(names) == joined[5]
    assert names[base[5] :] == list(programs)
    sizes = {
        name: len(chunk)
        for name, (_, chunk) in zip(names[base[5] :], records[base[5] :], strict=True)
    }
    added_bytes = sum(sizes.values())
    assert added_bytes == len(joined) - len(base)
    return joined, {
        "sha256": hashlib.sha256(joined).hexdigest(),
        "base_sha256": hashlib.sha256(base).hexdigest(),
        "base_bytes": len(base),
        "base_count": base[5],
        "bytes": len(joined),
        "count": joined[5],
        "shared_curves": joined[4],
        "new_references": info["references"],
        "new_paths": info["paths"],
        "new_used_curves": sum(u["references"] > 0 for u in info["uses"]),
        "added_bytes": added_bytes,
        "added_costs": {
            k: v
            for k, v in info["breakdown"].items()
            if k not in ("header", "primitives")
        },
        "record_bytes": sizes,
    }


def build(trial, baseline):
    data = json.loads((CACHE / "train.json").read_text())
    assert list(data) == WORDS
    programs, motions, trace = {}, {}, {}
    for name, drawings in data.items():
        assert len(drawings) == 48
        p = strokes.acquire(drawings) if baseline else detail.acquire(drawings)
        assert p["parts"], name
        if len(p["parts"]) == 1:
            prog, m = split.acquire(p, drawings)
        else:
            prog, m = p, learn.learn(p, drawings)
        programs[name] = prog
        motions[name] = m
        trace[name] = {
            "anchor": p["anchor"],
            "fit_sources": [part["sources"] for part in p["parts"]],
            "cuts": prog.get("cuts"),
            "active_modes": len(m["evidence"]),
            "support": m["support"],
        }
        print(name, p["anchor"], len(prog["parts"]), len(m["evidence"]), flush=True)
    joined, stats = combine(install.install(), programs, motions)
    stats["trace"] = trace
    tmp = CACHE / "pending.bin"
    tmp.write_bytes(joined)
    folder = CACHE if trial else OUT
    (folder / "storage.json").write_text(json.dumps(stats, indent=2) + "\n")
    tmp.replace(folder / "bank.bin")
    print(len(joined), stats["added_bytes"], stats["new_used_curves"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    build(args.trial or args.baseline, args.baseline)
