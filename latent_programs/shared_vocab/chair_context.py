"""Verify ambiguous seating hypotheses using independently measured surroundings."""

import json
from functools import lru_cache
from pathlib import Path

from .object_shapes import reindex


@lru_cache(maxsize=1)
def program():
    path = Path(__file__).resolve().parents[1] / "run/shared_vocab/chair_context.json"
    return json.loads(path.read_bytes())


def evidence(rows):
    """Separate attached part types from independent scene measurements."""
    roots = {}
    roles = {}
    children = {}
    uprights = {}
    chairs = []
    for j, (a, _, _) in enumerate(rows):
        name = a.get("role")
        if "parent" in a:
            k = roots[a["parent"]]
            children[k].add(name)
            if name in {"chair_slat", "chair_spindle"}:
                uprights[k] += 1
            roots[j] = k
        else:
            roles[j] = name
            roots[j] = j
            children[j] = set()
            uprights[j] = 0
            if name == "chair":
                chairs.append(j)
    if not chairs:
        return {}
    scene = set(roles.values()) - {"chair", None}
    related = {
        "floor_plane": bool(scene & {"floor", "tile_floor"}),
        "vertical_interior": bool(
            scene & {"wall", "side_wall", "back_wall", "curtain", "window_blinds"}
        ),
        "work_surface": bool(
            scene
            & {
                "desk",
                "shelf",
                "bookcase",
                "monitor_shelf",
                "countertop",
                "base_cabinets",
                "upper_cabinets",
            }
        ),
        "display_device": bool(scene & {"tv", "laptop", "keyboard"}),
        "room_ceiling": "ceiling" in scene,
        "table": "dining_table" in scene,
        "figure": "person" in scene,
        "peer": len(chairs) > 1,
    }
    info = {}
    for j in chairs:
        parts = children[j]
        info[j] = {
            **related,
            "supports": bool(parts & {"chair_leg", "caster"}),
            "uprights": bool(parts & {"chair_spindle", "chair_slat"}),
            "slats": uprights[j],
            "spindles": "chair_spindle" in parts,
            "raised_back": "chair_back" in parts,
            "armrest": "armrest" in parts,
            "multiple_parts": len(parts) >= 2,
        }
    return info


def refine(rows):
    """Remove an unsupported claim together with its descendants only."""
    if not any(a.get("role") == "chair" for a, _, _ in rows):
        return rows
    checks = program()["any"]
    skip = {
        j
        for j, d in evidence(rows).items()
        if not any(d[name] >= cut for name, cut in checks)
    }
    if not skip:
        return rows
    for j, (a, _, _) in enumerate(rows):
        if a.get("parent") in skip:
            skip.add(j)
    return reindex(rows, [j for j in range(len(rows)) if j not in skip])
