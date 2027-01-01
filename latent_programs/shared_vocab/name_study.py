"""Re-encode the frozen photo sample and attach reviewed names after inference."""

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from tabby.program import visibility

from .catalog import ROOT
from .cli import save
from .grounding import check_source, read_source
from .library import Library
from .observe import Observer, read_image
from .overlay import chart

RECORDS = ROOT / "run/shared_vocab"


def init():
    global lib, reader
    lib = Library()
    reader = Observer(lib)


def study(args):
    record, previous, dest, review = args
    uid = str(record["uid"])
    file = (
        previous / "pandas.png"
        if uid == "pandas"
        else ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png"
    )
    old = previous / uid
    folder = dest / "scenes" / uid
    z, meta = reader.encode(read_image(file))
    if (
        z != json.loads((old / "latent.json").read_bytes())
        or z["structure"] != record["structure"]
    ):
        raise ValueError("Encoding changed before review for " + uid)
    original = z
    trace = meta.pop("source")
    check_source(trace, z)
    for key, role in review.items():
        z = lib.edit(z, key, role=role)
    if lib.expand(z) != lib.expand(original):
        raise ValueError("Naming changed the expanded scene for " + uid)
    save(folder, lib, z, decisions=meta, source=trace)
    for name in ("tokens.json", "decoded.png", "direct.png"):
        if (old / name).read_bytes() != (folder / name).read_bytes():
            raise ValueError(f"Naming changed {name} for {uid}")
    data = json.loads((folder / "source.json").read_bytes())
    chart(
        data,
        file,
        "Familiar pair   /   catalog test" if uid == "pandas" else "COCO  " + uid,
    ).save(folder / "evidence.png")
    x, y, r, b = data["content_box"]
    for row in data["entities"]:
        e = row["evidence"]
        for a, c, d, f in [e["box"]] if "box" in e else e["segments"]:
            assert x <= a <= d <= r and y <= c <= f <= b and (a < d or c < f)
        if row["kind"] == "repeat":
            assert len(e["segments"]) == len(row["roots"])
    return {"uid": uid, "entities": data["entities"]}


def edit_checks(dest):
    """Count direct pixels and final 4x4 codec cells outside each edited entity."""
    library = Library()
    results = []
    for uid, selector, changes in [
        ("44138", "right monitor", {"move": [-24, -16]}),
        ("49573", "TV", {"move": [80, 0]}),
        ("69768", "shelves", {"count": 4}),
    ]:
        a = dest / "scenes" / uid
        b = dest / "edits" / uid
        path = a / "latent.json"
        z = json.loads(path.read_bytes())
        slot = library.resolve(z, selector)["id"]
        edited = library.edit(z, selector, **changes)
        save(b, library, edited, source=read_source(path, z))
        assert (
            read_source(path, z)["measurements"]
            == read_source(b / "latent.json", edited)["measurements"]
        )
        mask = np.zeros((256, 256), bool)
        for folder in [a, b]:
            scene = json.loads((folder / "scene.json").read_bytes())
            entities = json.loads((folder / "entities.json").read_bytes())
            roots = next(row["roots"] for row in entities if row["id"] == slot)
            ids = [
                i
                for i, s in enumerate(scene["surfaces"].values(), 1)
                if s["parent"] in roots
            ]
            mask |= np.isin(visibility(scene), ids).reshape(256, 2, 256, 2).any((1, 3))
        record = {"uid": uid, "selector": selector, "changes": changes}
        for kind in ("direct", "decoded"):
            first, last = [
                np.asarray(Image.open(folder / (kind + ".png"))) for folder in (a, b)
            ]
            changed = (first != last).any(-1)
            support = mask
            if kind == "decoded":
                support = (
                    mask.reshape(64, 4, 64, 4).any((1, 3)).repeat(4, 0).repeat(4, 1)
                )
            record[kind] = {
                "changed_pixels": int(changed.sum()),
                "outside_support": int((changed & ~support).sum()),
            }
            assert changed.any() and not (changed & ~support).any(), record
        results.append(record)
    (dest / "edits/checks.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    review = json.loads((RECORDS / "role_review.json").read_bytes())["assignments"]
    records = json.loads((RECORDS / "structure_audit.json").read_bytes())
    jobs = [
        (r, args.previous, args.dest, review.get(str(r["uid"]), {}))
        for r in records
        if r["uid"] != "pandas" or (args.previous / "pandas.png").exists()
    ]
    with Pool(args.workers, initializer=init) as pool:
        rows = list(pool.imap(study, jobs))
    photos = [r for r in rows if r["uid"] != "pandas"]
    items = [item for row in photos for item in row["entities"]]
    summary = {
        "photos": len(photos),
        "empty": sum(not r["entities"] for r in photos),
        "mapped": len(items),
        "by_kind": dict(Counter(e["kind"] for e in items)),
        "by_source": dict(Counter(e["source"] for e in items)),
        "reviewed_roles": dict(
            Counter(e["role"] for e in items if e["source"] == "assigned")
        ),
        "unchanged_replays": len(photos),
        "separate_familiar_control": sum(
            len(r["entities"]) for r in rows if r["uid"] == "pandas"
        ),
    }
    (args.dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    print(edit_checks(args.dest))


if __name__ == "__main__":
    main()
