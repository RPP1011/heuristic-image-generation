"""Test region corroboration alone on the frozen photo split. No template scan."""

import argparse
import json
from pathlib import Path

from vocab_evidence.features import unpad

from .catalog import ROOT
from .library import Library
from .observe import Observer, frame, read_image


def evaluate(observer):
    records = json.loads((ROOT / "run/vocab_evidence/evaluation.json").read_bytes())[
        "test"
    ]
    out = []
    for rec in records:
        uid = rec["uid"]
        rgb = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
        best, n = observer.support(frame(unpad(rgb))[0])
        item = {"uid": uid, "labels": rec["tags"], "regions": n, "prediction": None}
        if best:
            score, i, _flip, _center, _size, bounds, mae = best
            item.update(
                prediction=observer.rows[i]["concept"],
                dice=round(score, 4),
                box=bounds,
                color_error=round(mae, 4),
            )
        out.append(item)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    data = evaluate(Observer(Library()))
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    for subset in [data, [item for item in data if item["labels"]]]:
        calls = [x for x in subset if x["prediction"]]
        hits = [x for x in calls if x["prediction"] in x["labels"]]
        print(len(hits), "hits /", len(calls), "predictions /", len(subset), "frames")


if __name__ == "__main__":
    main()
