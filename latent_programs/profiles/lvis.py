"""Supplemental evaluator for the frozen maps. No imports from this module in fitting."""

import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import orjson

from knowledge.fetch import digest, get
from quality.data import sources
from recurrence.data import EARLIER

from .data import ROOT
from .predict import METHODS
from .score import COLUMNS, measure, polygon, summarize

SOURCE = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
DIGEST = "5cae9a3c79aadb667550c2b5dcf7f4d86e059a41ec91ef690225b667e28e9ba5"


def aliases(categories, words):
    names = {}
    ambiguous = {}
    pairs = {}
    for row in categories:
        options = {s.lower().replace("_", " ") for s in [row["name"], *row["synonyms"]]}
        matches = options & set(words)
        if len(matches) == 1:
            w = matches.pop()
            names[row["id"]] = w
            pairs[row["name"]] = w
        elif matches:
            ambiguous[row["name"]] = sorted(matches)
    return names, pairs, ambiguous


def exclude():
    blocked = set(map(int, sources()))
    for k in (*EARLIER, "recurrence", "extent", "profiles"):
        blocked.update(
            map(int, json.loads(Path("run", k, "split.json").read_bytes())["test_ids"])
        )
    return blocked


def run():
    with np.load(ROOT / "predictions.npz") as f:
        words = f["words"].tolist()
        assert f["methods"].tolist() == METHODS
        maps = dict(zip(words, f["forecasts"].astype(float) / 65535, strict=True))
    path = get("lvis_v1_val.json.zip", SOURCE, 260000000)
    assert digest(path) == DIGEST
    with ZipFile(path) as f:
        data = orjson.loads(f.read("lvis_v1_val.json"))
    names, pairs, ambiguous = aliases(data["categories"], words)
    ids = {r["id"]: int(Path(r["coco_url"]).stem) for r in data["images"]}
    assert len(set(ids.values())) == len(ids)
    blocked = exclude()
    overlap = sorted(set(ids.values()) & blocked)
    print(
        len(ids),
        len(overlap),
        len(names),
        sorted(set(words) - set(names.values())),
        flush=True,
    )
    counts = defaultdict(int)
    rows = []
    for a in data["annotations"]:
        uid = ids[a["image_id"]]
        if uid in blocked:
            counts["overlap"] += 1
            continue
        if a["category_id"] not in names:
            counts["unmatched"] += 1
            continue
        if a.get("iscrowd"):
            counts["crowd"] += 1
            continue
        w = names[a["category_id"]]
        t = polygon(a["segmentation"])
        if t is None:
            counts["invalid"] += 1
            continue
        rows.append([uid, a["id"], w, measure(maps[w], t).tolist()])
    result = summarize(rows, words)
    result.update(
        source=SOURCE,
        digest=DIGEST,
        methods=METHODS,
        columns=COLUMNS,
        instances=len(rows),
        test_images=len(ids) - len(overlap),
        matched_images=len({r[0] for r in rows}),
        overlap=overlap,
        excluded=counts,
        categories=pairs,
        ambiguous=ambiguous,
    )
    (ROOT / "lvis.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(
        ROOT / "lvis.npz",
        keys=np.array([r[:3] for r in rows]),
        values=np.asarray([r[3] for r in rows]),
    )
    print(len(rows), result["matched_images"], counts)
    for g in ["all", "original", "lessons"]:
        d = result[g]
        if d["terms"]:
            print(
                g,
                len(d["terms"]),
                d["instances"],
                np.array(d["mean"])[:, 0, 0].round(5),
            )
            print(
                np.array(d["reduction_vs"])[:4, 0].round(5),
                np.array(d["decoded_over_previous"])[0].round(5),
            )


if __name__ == "__main__":
    run()
