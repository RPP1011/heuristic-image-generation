"""Probe one or more role-specific combinations of shared image measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

from .catalog import ROOT
from .coverage_study import latent
from .label_reliability import agreement
from .label_tables import discretize, score
from .proposal_outline import trace
from .region_primitives import proposals

BANK = ROOT / "run/shared_vocab/label_tables.json"


def rank(features, program, *, roles=None, objects=False, raw=False):
    """Choose a single location for each supported role, before occlusion."""
    fields = discretize(features, program["cuts"])
    offers = []
    for name, item in program["models"].items():
        if (roles is not None and name not in roles) or (
            objects and not item["object_class"]
        ):
            continue
        if not item["tables"] or (not raw and not item["agreement"]):
            continue
        evidence = score(fields, item)
        if not len(evidence):
            continue
        j = int(evidence.argmax())
        value = round(float(evidence[j]), 6)
        if value <= 0:
            continue
        quality = agreement(value, item["agreement"])
        if not raw and quality <= 0:
            continue
        offers.append((name, j, value, quality))
    if raw:
        return sorted(offers, key=lambda r: -r[2])
    return sorted(offers, key=lambda r: (-r[3], -r[2]))


def encode(
    gray,
    program,
    version,
    *,
    limit=1,
    roles=None,
    objects=False,
    raw=False,
    boxes=False,
):
    """Keep the measurement decisions separate from the editable scene."""
    if not 1 <= limit <= 96:
        raise ValueError("Expected a limit of 1 to 96 pieces")
    if roles is not None and set(roles) - program["models"].keys():
        raise ValueError("Unknown role")
    rects, features = proposals(gray)
    offers = rank(features, program, roles=roles, objects=objects, raw=raw)[:limit]
    fields = discretize(features, program["cuts"]) if offers else {}
    rows = []
    decisions = []
    for name, j, value, quality in reversed(offers):
        item = program["models"][name]
        rect = rects[j]
        q = trace(gray, rect) if item["contour"] and not boxes else None
        traced = q is not None
        if not traced:
            x, y, r, b = rect
            q = np.array([[x, y], [r, y], [r, b], [x, b]])
        rows.append(({"role": name, "form": item["form"]}, q, "primitive tables"))
        contributions = []
        for term in item["tables"]:
            a, b = term["fields"]
            u, v = int(fields[a][j]), int(fields[b][j])
            contributions.append(
                {
                    "fields": [a, b],
                    "measurements": [float(features[a][j]), float(features[b][j])],
                    "bins": [u, v],
                    "log_lift": term["log_lift"][8 * u + v],
                }
            )
        decisions.append(
            {
                "role": name,
                "rect": rect.tolist(),
                "polygon": q.tolist(),
                "traced": traced,
                "log_lift": value,
                "agreement": quality,
                "terms": contributions,
            }
        )
    return latent(np.array(gray.shape[::-1]), rows, version), decisions


def main():
    import cv2 as cv

    from .cli import save
    from .library import Library
    from .observe import read_image
    from .room_rules import search_rgb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--role", action="append", help="Repeat to select several roles"
    )
    parser.add_argument(
        "--objects", action="store_true", help="Limit to benchmark categories"
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument(
        "--raw", action="store_true", help="Skip the cross-photo agreement filter"
    )
    parser.add_argument(
        "--boxes", action="store_true", help="Disable learned contour selection"
    )
    args = parser.parse_args()
    program = json.loads(BANK.read_bytes())
    if args.role:
        for role in args.role:
            if role not in program["models"]:
                parser.error(f"Unknown role {role}")
    gray = cv.cvtColor(search_rgb(read_image(args.image)), cv.COLOR_RGB2GRAY)
    lib = Library()
    z, decisions = encode(
        gray,
        program,
        lib.version,
        limit=args.limit,
        roles=args.role,
        objects=args.objects,
        raw=args.raw,
        boxes=args.boxes,
    )
    report = {"experimental": True, "offers": decisions}
    if args.role:
        report["support"] = {
            n: {k: b[k] for k in ("teacher_photos", "positive_photos")}
            | {"active": bool(b["tables"]), "supported": bool(b["agreement"])}
            for n, b in program["models"].items()
            if n in args.role
        }
    save(args.out, lib, z, decisions=report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
