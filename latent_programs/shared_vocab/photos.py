"""Evaluate the complete RGB path on the photo tagger's held-out split."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from .catalog import ROOT
from .library import Library
from .observe import Observer, read_image


def init():
    global observer
    observer = Observer(Library())


def check(record):
    uid = record["uid"]
    rgb = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
    latent, meta = observer.encode(rgb)
    return {
        "uid": uid,
        "labels": record["tags"],
        "method": meta["method"],
        "instances": latent["instances"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    catalog = Library()
    catalog.index()
    records = json.loads((ROOT / "run/vocab_evidence/evaluation.json").read_bytes())[
        "test"
    ]
    out = []
    with Pool(args.workers, initializer=init) as pool:
        for row in pool.imap(check, records):
            out.append(row)
            if len(out) % 50 == 0:
                print(len(out), flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for subset in [out, [item for item in out if item["labels"]]]:
        calls = [x for x in subset if x["instances"]]
        hits = [
            x for x in calls if any(r["concept"] in x["labels"] for r in x["instances"])
        ]
        print(
            len(hits),
            "frames with a hit /",
            len(calls),
            "nonempty /",
            len(subset),
            "frames",
        )


if __name__ == "__main__":
    main()
