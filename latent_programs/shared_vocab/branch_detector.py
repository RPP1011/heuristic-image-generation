"""Independent decision trees over shared, inspectable image primitives."""

import json
from functools import lru_cache

import numpy as np

from . import region_primitives, region_profiles
from .catalog import ROOT

BANK = ROOT / "run/shared_vocab/branch_rules.json"


@lru_cache(maxsize=4)
def programs(search="contour"):
    if search in {"bridge", "pooled", "layout"}:
        return json.loads(BANK.with_name(f"{search}_rules.json").read_bytes())
    if search != "contour":
        raise ValueError("Unknown proposal search")
    core = json.loads(BANK.read_bytes())
    parts = json.loads(BANK.with_name("branch_parts.json").read_bytes())
    if (
        core["fields"] != parts["fields"]
        or core["roles"].keys() & parts["roles"].keys()
    ):
        raise ValueError("Inconsistent detector bank")
    core["roles"].update(parts["roles"])
    return core


@lru_cache(maxsize=128)
def compile_role(role, search="contour"):
    """Pack tree paths into arrays for parallel traversal over all regions."""
    nodes = []

    def visit(tree):
        k = len(nodes)
        nodes.append(None)
        if isinstance(tree, list):
            field, cut, yes, no = tree
            nodes[k] = (field, cut, visit(yes), visit(no))
        else:
            nodes[k] = (0, tree, k, k)
        return k

    roots = np.array([visit(t) for t in programs(search)["roles"][role]])
    f, t, a, b = zip(*nodes)
    return roots, np.array(f), np.array(t), np.array(a), np.array(b)


def score(role, x, *, search="contour"):
    roots, fields, threshold, left, right = compile_role(role, search)
    sites = np.arange(len(x))[:, None]
    k = np.broadcast_to(roots, (len(x), len(roots)))
    for _ in range(10):
        k = np.where(x[sites, fields[k]] <= threshold[k], left[k], right[k])
    return threshold[k].mean(1).astype("f")


def explain(role, row, *, search="contour"):
    """List all taken paths for one candidate, including the observed values."""
    names = programs(search)["fields"]
    paths = []
    for tree in programs(search)["roles"][role]:
        path = []
        while isinstance(tree, list):
            index, cut, left, right = tree
            x = float(row[index])
            path.append([names[index], x, "<=" if x <= cut else ">", cut])
            tree = left if x <= cut else right
        paths.append({"tests": path, "vote": tree})
    return paths


def select(rects, values, *, minimum=0.02, limit=4):
    """Retain spatially distinct proposals, allowing multiple sites per label."""
    keep = []
    idx = np.flatnonzero((values >= minimum) & (values > 0))
    for j in idx[np.argsort(-values[idx], kind="stable")]:
        x, y, r, b = rects[j]
        for k in keep:
            a, t, u, v = rects[k]
            common = max(0, min(r, u) - max(x, a)) * max(0, min(b, v) - max(y, t))
            if common >= 0.36 * ((r - x) * (b - y) + (u - a) * (v - t) - common):
                break
        else:
            keep.append(int(j))
            if len(keep) >= limit:
                break
    return keep


def regions(gray, *, search="contour"):
    if search in {"bridge", "pooled", "layout"}:
        from .bridge_regions import search as new_regions

        base = region_primitives.boxes(gray)
        rects = new_regions(gray, len(base))
        if search != "bridge":
            rects = np.vstack([base, rects])
        f = region_primitives.measurements(gray, rects)
    else:
        rects, f = region_primitives.proposals(gray)
    f.update(region_profiles.profiles(gray, rects))
    if search == "layout":
        from .edge_layout import layout

        f.update(layout(gray, rects))
    x = np.stack([f[n] for n in programs(search)["fields"]], axis=1)
    return rects, x


def rank(rects, x, roles, *, minimum=0.02, limit=4, search="contour"):
    offers = []
    for n in roles:
        votes = score(n, x, search=search)
        for j in select(rects, votes, minimum=minimum, limit=limit):
            offers.append((n, j, round(float(votes[j]), 7)))
    return sorted(offers, key=lambda a: -a[2])
