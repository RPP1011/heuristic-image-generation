"""Read aggregate annotated area per noun on locally cached training frames only."""

import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/vocab_evidence"
FRAMES = ROOT / "cache/inverse_frames"
OUT = ROOT / "run/vocab_evidence"


def ledger():
    import orjson

    ids = {int(p.name.split("-")[0]) for p in FRAMES.glob("*-frame.rgb.png")}
    with ZipFile(ROOT / "cache/knowledge/annotations.zip") as archive:
        data = orjson.loads(archive.read("annotations/instances_train2017.json"))
    categories = {r["id"]: r["name"].replace(" ", "_") for r in data["categories"]}
    areas = {r["id"]: r["width"] * r["height"] for r in data["images"] if r["id"] in ids}
    labels = {uid: defaultdict(float) for uid in ids}
    for a in data["annotations"]:
        uid = a["image_id"]
        if uid in ids and not a["iscrowd"]:
            labels[uid][categories[a["category_id"]]] += a["area"] / areas[uid]
    CACHE.mkdir(exist_ok=True, parents=True)
    (CACHE / "labels.json").write_text(json.dumps(labels, sort_keys=True))
    return labels


if __name__ == "__main__":
    from collections import Counter

    data = ledger()
    for min_area in [0.04, 0.08]:
        print(
            len(data), min_area, Counter(n for row in data.values() for n, a in row.items() if a >= min_area)
        )
