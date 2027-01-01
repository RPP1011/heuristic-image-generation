"""Measure the combined encoder and isolate changes due to class vs geometry."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .evaluate import aggregate, check_edit, evaluate
from .sources import ROSTER, RUN

OUT = RUN / "v2"


def separate(old, new):
    rows = []
    for a, b in zip(old, new, strict=True):
        assert a["uid"] == b["uid"]
        # With a different predicted family, all top-level subject matches
        # vanish. Shared child names can still match, so recompute using the
        # old encoder with the new prediction as input and vice versa.
        row = {"uid": a["uid"]}
        for tag, pred, geom in [
            ("v1", a, a),
            ("recognition_only", b, a),
            ("geometry_only", a, b),
            ("v2", b, b),
        ]:
            label = pred["image"]["guessed"]
            if label == geom["image"]["guessed"]:
                record = geom["image"]
            elif label == geom["truth"]:
                record = geom["supplied_label"]
            else:
                record = swapped(geom, label, geom is b)
            row[tag] = {
                k: record[k] for k in ["correct", "subject_iou", "placed_f1", "soft_f1"]
            }
        rows.append(row)
    summary = {
        tag: {k: float(np.mean([r[tag][k] for r in rows])) for k in rows[0][tag]}
        for tag in rows[0]
        if tag != "uid"
    }
    return {"summary": summary, "cases": rows}


def swapped(row, label, enhanced):
    from .encode import encode
    from .evaluate import compare
    from .learn import load
    from .sources import CACHE, load_skill

    skill = load_skill()
    k = row["uid"]
    ref, b = skill.reference(CACHE / f"{k}.jpg")
    name = ("v2-" if enhanced else "") + f"fold-{row['fold']}"
    scene, _ = encode(*load(CACHE / name), ref, b, forced=label)
    return compare(
        scene, label, skill.read(RUN / f"teachers/{k}/scene.json"), row["truth"]
    )


def storage():
    model = json.loads((OUT / "model/layout.json").read_bytes())
    uses = Counter(
        s.get("shape") for g in model["graphs"].values() for s in g["surfaces"]
    )
    return {
        "individual_shapes": uses.pop(None, 0),
        "shared_shapes": len(model["shapes"]),
        "uses": dict(uses),
        "model_bytes": sum(p.stat().st_size for p in (OUT / "model").iterdir()),
    }


def main():
    jobs = [(name, i, k) for name, row in ROSTER.items() for i, k in enumerate(row)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(partial(evaluate, enhanced=True), jobs))
    old = json.loads((RUN / "evaluation.json").read_bytes())["cases"]
    control = separate(old, rows)
    (OUT / "controls.json").write_text(json.dumps(control, indent=2) + "\n")
    report = aggregate(rows)
    report["edit"] = check_edit(OUT)
    report["storage"] = storage()
    print(json.dumps(report, indent=2))
    print(json.dumps(control["summary"], indent=2))
    (OUT / "evaluation.json").write_text(
        json.dumps({**report, "cases": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
