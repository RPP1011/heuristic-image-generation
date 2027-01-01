"""Individual placement and visibility checks for structural proposals."""

from .shape_search import insert_families


def recover(rows, size, shape, walkers, groups, cars, tables, *, trace=False):
    """New proposals share a fixed set of prior witnesses across all searches."""
    from . import assembly_shape, recall_shape, traffic_row_shape

    paired = [(s, parts, details) for s, parts, _, details in groups]
    rows = recall_shape.insert(
        rows,
        size,
        shape,
        paired,
        minimum=-float("inf"),
        rule=assembly_shape.RULE,
        trace=trace,
    )
    rows = recall_shape.insert(rows, size, shape, walkers, trace=trace)
    rows = traffic_row_shape.insert(rows, size, cars, trace=trace)
    return extend(rows, size, tables, trace=trace, foreground=False)


def relations(rows, size, gray, rgb, canopies, bottles, *, trace=False):
    """Test a proposed grouping against competing explanations of its parts."""
    from . import dim_room_shape, part_conflicts

    rows = dim_room_shape.refine(rows, size, gray, rgb, trace=trace)
    rows = part_conflicts.resolve(rows, size, gray.shape)
    # Allow two sample intervals per seam before accepting convergence.
    canopies = [item for item in canopies if item[3]["seam_taper"] >= 4 * 0.02]
    rows = extend(rows, size, canopies, trace=trace)
    if part_conflicts.patterned(gray, bottles):
        return rows
    return extend(rows, size, bottles, trace=trace)


def insert_repetitions(rows, size, cabins, formations, dishes, *, trace=False):
    """Group repeated observations and keep the food in front of the serving dish."""
    from .shape_search import already_present

    rows = extend(rows, size, cabins, trace=trace)
    rows = extend(rows, size, formations, trace=trace)
    novel = []
    for item in dishes:
        anchor = item[1][0][1] * size
        if not any(
            already_present(rows, name, anchor) for name in ("plate", "bowl", "cup")
        ):
            novel.append(item)
    return extend(rows, size, novel, trace=trace, foreground=False)


def verify_regions(rows, size, gray, rgb, aircraft, cycles, rings, *, trace=False):
    """Apply independent tests before merging measured objects into the scene."""
    from . import sash_shape

    rows = extend(rows, size, aircraft, trace=trace)
    # A cropped pair of apparent wheels can be a sign or folded fabric.
    # This extension requires a separately supported rack. The earlier
    # full bicycle search continues to handle ordinary frames.
    racks = [item for item in cycles if item[3].get("paired_rails")]
    rows = extend(rows, size, racks, trace=trace)
    if not any(a.get("role") == "donut" for a, _, _ in rows):
        rows = extend(rows, size, rings, trace=trace)
    return sash_shape.refine(rows, size, gray, rgb, trace=trace)


def inspect_parts(rows, size, gray, rgb, cycles, *, trace=False):
    """Check seating support before adding new foreground and background pieces."""
    from . import chair_context, open_sky, slatted_shape

    rows = chair_context.refine(rows)
    rows = extend(rows, size, cycles, trace=trace)
    rows = slatted_shape.refine(rows, size, gray, rgb, trace=trace)
    return open_sky.refine(rows, size, gray, rgb, trace=trace)


def revisit(rows, size, gray, rgb, people, consoles, *, trace=False):
    """Check nearby figures, nested appliances and the remaining open background."""
    from . import folds_shape, skyline_shape, witness_shape

    rows = witness_shape.insert(rows, size, people, trace=trace)
    rows = extend(rows, size, consoles, trace=trace)
    rows = folds_shape.refine(rows, size, gray, rgb, trace=trace)
    return skyline_shape.refine(rows, size, gray, rgb, trace=trace)


def discover(rows, size, distant, food, *, trace=False):
    """Keep distant objects behind existing claims and sliced food in front."""
    previous = extend(rows, size, distant, trace=trace, foreground=False)
    return extend(previous, size, food, trace=trace)


def context(rows, size, gray, rgb, stacks, *, trace=False):
    """Measure foregrounds before using accepted devices to locate supporting surfaces."""
    from . import claim_order, furnish_shape, ring_neighbors, workstation_shape

    rows = workstation_shape.refine(rows, size, gray, trace=trace)
    rows = furnish_shape.refine(rows, size, gray, trace=trace)
    rows = extend(rows, size, stacks, trace=trace)
    rows = claim_order.resolve(rows, size, gray.shape)
    return ring_neighbors.refine(rows, size, rgb, trace=trace)


def complete(rows, size, gray, people, bowls, *, trace=False, interiors=True):
    """Commit simultaneous hypotheses while keeping supporting surfaces behind."""
    from . import interior2_shape, paired_shape

    if interiors:
        rows = interior2_shape.refine(rows, size, gray, trace=trace)
    rows = paired_shape.insert(rows, size, people, trace=trace)
    return insert_families(rows, size, bowls, trace=trace, visible_rim=True)


def extend(rows, size, items, *, trace=False, foreground=True):
    """Keep each measured contour independently editable in front of broad regions."""
    if trace:
        items = [
            (score, parts, rule, {"method": "RGB rules", **details})
            for score, parts, rule, details in items
        ]
    return insert_families(rows, size, items, trace=trace, foreground=foreground)


def finish(rows, size, gray, people, items, *, trace=False, surfaces=True):
    """Commit simultaneous proposals without using them as new witnesses."""
    from . import backing_shape, peer_shape

    if surfaces:
        rows = backing_shape.refine(rows, size, gray, trace=trace)
    rows = peer_shape.insert(rows, size, people, trace=trace)
    if trace:
        items = [
            (score, parts, rule, {"method": "RGB rules", **details})
            for score, parts, rule, details in items
        ]
    return insert_families(rows, size, items, trace=trace)
