"""Report replay and independent-photo tests separately. No training or fitting."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .catalog import ROOT, summary
from .library import Library
from .observe import Observer, read_image


def recovery(observer):
    results = []
    for row, view in zip(observer.rows, observer.views, strict=True):
        if "part" in row:
            continue
        # Only RGB crosses the boundary. No template name, alpha or foreground box.
        latent, _ = observer.encode(view[:, :, :3])
        hits = latent["instances"]
        correct = (
            len(hits) == 1
            and all(hits[0].get(k) == v for k, v in row.items())
            and "part" not in hits[0]
        )
        results.append({**row, "exact": correct, "got": [r["concept"] for r in hits]})
    return results


def audit(observer):
    roster = json.loads((ROOT / "semantic_fit/pool.json").read_bytes())["audit"]
    results = []
    for target, ids in roster.items():
        for uid in ids:
            rgb = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
            latent, meta = observer.encode(rgb, evidence=True)
            names = [r["concept"] for r in latent["instances"]]
            best = list(meta["global_evidence"]["top_five"])
            results.append(
                {
                    "uid": uid,
                    "target": target,
                    "detected": names,
                    "global": best,
                    "method": meta["method"],
                    "region": meta.get("region_match"),
                    "candidates": meta["candidates"][:2],
                }
            )
            print(uid, target, names, best[:1], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Also check the frozen 18-photo audit, requires local COCO frames.",
    )
    args = parser.parse_args()
    lib = Library()
    observer = Observer(lib)
    data = {"catalog": summary(lib.data), "recovery": recovery(observer)}
    print(
        "Replay correct",
        Counter(r["variant"] for r in data["recovery"] if r["exact"]),
        flush=True,
    )
    if args.audit:
        data["audit"] = audit(observer)
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
