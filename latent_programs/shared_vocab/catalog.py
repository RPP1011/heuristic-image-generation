"""Build one source-free subject dictionary for both input paths."""

import argparse
import base64
import json
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from posebank.install import records
from tabby.program import apply, poly, transform

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT.parent / "docs" / "vocabulary.json"


def compact(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def factor(line):
    # Pick a local affine frame. Normalizing by two edges allows any pose
    # of a recurring polygon to share one outline, including reflections.
    xy = np.array(line, dtype=float).reshape(-1, 2)
    d = xy - xy[0]
    first = d[np.argmax((d * d).sum(1))]
    area = first[0] * d[:, 1] - first[1] * d[:, 0]
    second = d[np.argmax(abs(area))]
    mat = np.stack([first, second])
    if abs(np.linalg.det(mat)) < 1e-8:
        mat = np.eye(2)
    basis = (d @ np.linalg.inv(mat)).round(5)
    basis[basis == 0] = 0.0
    if np.max(abs(basis @ mat - d)) > 0.02:
        raise ValueError("Outline factoring moved a point by more than 0.02 units")

    def clean(a):
        return [int(x) if int(x) == x else float(x) for x in a.ravel()]

    return clean(basis), clean(np.r_[xy[0], mat.ravel()].round(8))


def pack_scene(raw, shapes):
    p = deepcopy(raw)
    g = p["groups"]
    assert g.pop("world") == {"pivot": [128, 128]}
    groups = {**g, "world": {"pivot": [128, 128]}}
    bounds = []
    parts = defaultdict(list)
    for obj in p["surfaces"].values():
        bounds.append(apply(transform(obj["parent"], groups), poly(obj)))
        k = obj["parent"]
        while k != "world":
            parts[k].append(bounds[-1])
            k = groups[k]["parent"]
        shape, affine = factor(obj.pop("outline"))
        ident = sha256(compact(shape).encode()).hexdigest()[:16]
        assert shapes.setdefault(ident, shape) == shape
        obj.update(shape=ident, affine=affine)
    xy = np.concatenate(bounds)

    def box(x):
        return {
            "center": ((x.max(0) + x.min(0)) / 2).round(5).tolist(),
            "span": round(float(np.ptp(x, axis=0).max()), 5),
        }

    return {
        **box(xy),
        "parts": {k: box(np.concatenate(lines)) for k, lines in parts.items()},
        "groups": g,
        "surfaces": p["surfaces"],
        "patterns": p.get("patterns", {}),
    }


def plural(word):
    if word in ("fish", "sheep", "scissors", "drums", "headphones"):
        return word
    if word.endswith(("s", "sh", "x", "ch")):
        return word + "es"
    if word.endswith("y") and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def build(sources, bank):
    shapes = {}
    concepts = {}
    for kind, entries in sources:
        for key, row in entries.items():
            word = key.replace("_", " ")
            concept = concepts.setdefault(key, {"aliases": [], "variants": {}})
            concept["aliases"] = sorted({word, *concept["aliases"], *row["aliases"]})
            if kind in concept["variants"]:
                raise ValueError(f"Duplicate {key} {kind}")
            concept["variants"][kind] = {
                "source": row["source"],
                **pack_scene(row["scene"], shapes),
            }
    for _, record in records(bank):
        word = record[1 : record[0] + 1].decode()
        key = word.replace(" ", "_")
        concept = concepts.setdefault(key, {"aliases": [], "variants": {}})
        concept["aliases"] = sorted({*concept["aliases"], word, plural(word)})
        concept["variants"]["sketch"] = {"source": "Quick, Draw! / PB01", "word": word}
    # A canonical noun takes precedence over another subject's synonym.
    direct = {
        alias: w
        for w in concepts
        for alias in (w.replace("_", " "), plural(w.replace("_", " ")))
        if alias in concepts[w]["aliases"]
    }
    winners = dict(direct)
    for key, c in concepts.items():
        c["aliases"] = [w for w in c["aliases"] if winners.setdefault(w, key) == key]
    data = {
        "format": "shared-v1",
        "concepts": concepts,
        "shapes": shapes,
        "curves": base64.b64encode(bank).decode(),
    }
    data["version"] = sha256(compact(data).encode()).hexdigest()[:16]
    return data


def summary(data):
    uses = defaultdict(set)
    styles = Counter()
    count = 0
    for key, c in data["concepts"].items():
        for kind, program in c["variants"].items():
            styles[kind] += 1
            for obj in program.get("surfaces", {}).values():
                uses[obj["shape"]].add(key)
                count += 1
    packed = base64.b64decode(data["curves"])
    return {
        "version": data["version"],
        "concepts": len(data["concepts"]),
        "variants": dict(styles),
        "surfaces": count,
        "unique_outlines": len(uses),
        "cross_subject_outlines": sum(len(v) > 1 for v in uses.values()),
        "curve_primitives": packed[4],
        "curve_bank_bytes": len(packed),
        "json_bytes": len(compact(data).encode()) + 1,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--skip-posters", action="store_true")
    args = cli.parse_args()
    from vocab_photos.build import entries as photos
    from vocab_struct.build import entries

    sources = [("structural", entries()), ("photo", photos())]
    if not args.skip_posters:
        posters = json.loads(
            subprocess.check_output(["node", "vocab_posters/build.mjs"], cwd=ROOT)
        )
        sources.append(("poster", posters))
    data = build(sources, (ROOT / "run/vocab_sketch/bank.bin").read_bytes())
    args.out.write_text(compact(data) + "\n")
    print(summary(data))


if __name__ == "__main__":
    main()
