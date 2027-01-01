"""Inspect repeated per-label predictions on an unpadded RGB photo."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import branch_detector, proposal_outline
from .coverage_study import latent


@lru_cache(maxsize=1)
def metadata():
    return json.loads(
        branch_detector.BANK.with_name("branch_inventory.json").read_bytes()
    )


def encode(
    gray,
    version,
    *,
    roles=None,
    minimum=0.02,
    limit=4,
    boxes=False,
    balance=0.0,
    search="contour",
):
    """The most strongly supported regions are drawn last in the latent."""
    if not 1 <= limit <= 96 or not 0 <= minimum <= 1:
        raise ValueError("Limit must be 1 to 96 and minimum between zero and one")
    if not 0 <= balance <= 1:
        raise ValueError("Balance must be between zero and one")
    programs = branch_detector.programs(search)
    available = programs["roles"]
    bank = metadata()
    if roles is None:
        roles = [n for n in available if bank[n]["object_class"]]
    if set(roles) - bank.keys():
        raise ValueError("Unknown role")
    requested = [n for n in dict.fromkeys(roles) if n in available]
    rects, x = branch_detector.regions(gray, search=search)
    ranked = branch_detector.rank(
        rects, x, requested, minimum=minimum, limit=4, search=search
    )

    def priority(item):
        name, _, votes = item
        count = (
            programs["counts"][name]
            if "counts" in programs
            else bank[name]["positive_windows"]
        )
        return votes / count**balance

    if balance:
        ranked.sort(key=priority, reverse=True)
    rows = []
    reports = []
    for name, j, w in reversed(ranked[:limit]):
        rect = rects[j]
        q = (
            proposal_outline.trace(gray, rect)
            if bank[name]["contour"] and not boxes
            else None
        )
        traced = q is not None
        if not traced:
            a, t, r, b = rect
            q = np.array([[a, t], [r, t], [r, b], [a, b]])
        rows.append(({"role": name, "form": bank[name]["form"]}, q, "decision trees"))
        reports.append(
            {
                "role": name,
                "rect": rect.tolist(),
                "outline": q.tolist(),
                "traced": traced,
                "mean_vote": w,
                "ranking_score": priority((name, j, w)),
                "trees": branch_detector.explain(name, x[j], search=search),
            }
        )
    z = latent(np.array(gray.shape[::-1]), rows, version)
    return z, {
        "experimental": True,
        "search": search,
        "balance": balance,
        "unsupported": sorted(set(roles) - set(requested)),
        "offers": reports,
    }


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
        "--role",
        action="append",
        help="Repeat for specific roles. Defaults to all supported benchmark objects.",
    )
    parser.add_argument(
        "--search",
        choices=["contour", "bridge", "pooled", "layout"],
        default="contour",
        help="Experimental region source and matching decision trees",
    )
    parser.add_argument("--minimum", type=float, default=0.02)
    parser.add_argument(
        "--balance",
        type=float,
        default=0.0,
        help="Divide votes by the training example count raised to this power (0 to 1)",
    )
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument(
        "--boxes", action="store_true", help="Turn off the learned contour choice"
    )
    args = parser.parse_args()
    lib = Library()
    gray = cv.cvtColor(search_rgb(read_image(args.image)), cv.COLOR_RGB2GRAY)
    try:
        z, decisions = encode(
            gray,
            lib.version,
            roles=args.role,
            minimum=args.minimum,
            limit=args.limit,
            boxes=args.boxes,
            balance=args.balance,
            search=args.search,
        )
    except ValueError as exc:
        parser.error(str(exc))
    save(args.out, lib, z, decisions=decisions)
    print(
        json.dumps(
            {
                "roles": [e["role"] for e in decisions["offers"]],
                "unsupported": decisions["unsupported"],
            }
        )
    )


if __name__ == "__main__":
    main()
