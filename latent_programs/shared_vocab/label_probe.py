"""Run experimental detectors independently on an unpadded RGB photograph."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import horizon_features, label_pairs, label_rules, region_primitives, vote_rules
from .catalog import ROOT
from .coverage_study import latent

BANK = ROOT / "run/shared_vocab/label_bank.json"


def _quadrilateral(rect):
    x, y, r, b = rect
    return np.array([[x, y], [r, y], [r, b], [x, b]])


def _contour(gray, model):
    for q, extra in horizon_features.candidates(gray):
        rect = np.r_[np.floor(q.min(0)), np.ceil(q.max(0))].reshape(1, 4)
        f = region_primitives.measurements(gray, rect)
        f.update({k: np.asarray([v]) for k, v in extra.items()})
        value = float(vote_rules.score(f, model)[0])
        if value > model["minimum"]:
            return q, value
    return None


def detect(gray, models, method="clauses", minimum=0.5):
    """At most one result per requested label. Only paired mode uses neighboring parts."""
    if method not in {"clauses", "votes", "contour", "paired"}:
        raise ValueError(method)
    if method != "contour":
        rects, features = region_primitives.proposals(gray)
    if method == "paired":
        rules = {n: m["relations"] for n, m in models.items() if "relations" in m}
        ranked = label_pairs.rerank(rects, features, models, rules)
        offers = [
            (n, _quadrilateral(rects[j]), weight)
            for n, (j, weight, bonus) in ranked.items()
            if weight >= minimum
        ]
        return sorted(offers, key=lambda a: -a[2])
    offers = []
    for name, model in models.items():
        if method == "contour":
            if "contour" not in model:
                continue
            result = _contour(gray, model["contour"])
            if result is None:
                continue
            q, value = result
        else:
            if not len(rects):
                continue
            if method == "votes":
                if "votes" not in model:
                    continue
                scores = vote_rules.score(features, model["votes"])
                limit = model["votes"]["calibration"][0]
            else:
                scores = label_rules.score(features, model)
                limit = minimum
            j = scores.argmax()
            value = float(scores[j])
            if value <= 0 or value < limit:
                continue
            q = _quadrilateral(rects[j])
        offers.append((name, q, value))
    return sorted(offers, key=lambda a: -a[2])


def encode(
    gray, models, version, *, method="clauses", minimum=0.5, limit=1, roles=None
):
    """Export experimental hypotheses through the same quantizer as the encoder."""
    if not 1 <= limit <= 96:
        raise ValueError("Expected a limit of 1 to 96 pieces")
    selected = [
        r
        for r in detect(gray, models, method, minimum)
        if roles is None or r[0] in roles
    ][:limit]
    rows = []
    trace = []
    for name, q, w in reversed(selected):
        rows.append(({"role": name, "form": models[name]["form"]}, q, method))
        trace.append(
            {"role": name, "method": method, "score": w, "polygon": q.tolist()}
        )
    return latent(np.array(gray.shape[::-1]), rows, version), trace


def main():
    from .cli import save
    from .library import Library
    from .observe import read_image
    from .room_rules import search_rgb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", action="append", help="Repeat for independent roles")
    parser.add_argument(
        "--method", choices=["clauses", "votes", "contour", "paired"], default="clauses"
    )
    parser.add_argument(
        "--minimum", type=float, default=0.5, help="Minimum clause weight"
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument(
        "--objects", action="store_true", help="Only emit benchmark object classes"
    )
    args = parser.parse_args()
    bank = json.loads(BANK.read_bytes())
    if args.role:
        for role in args.role:
            if role not in bank:
                parser.error(f"Unknown role {role}")
    roles = set(args.role or bank)
    if args.objects:
        roles &= {name for name, rule in bank.items() if rule["object_class"]}
    if args.method != "paired":
        bank = {n: b for n, b in bank.items() if n in roles}
    gray = cv.cvtColor(search_rgb(read_image(args.image)), cv.COLOR_RGB2GRAY)
    lib = Library()
    z, trace = encode(
        gray,
        bank,
        lib.version,
        method=args.method,
        minimum=args.minimum,
        limit=args.limit,
        roles=roles,
    )
    save(args.out, lib, z, decisions={"experimental": True, "offers": trace})
    print(json.dumps(trace))


if __name__ == "__main__":
    main()
