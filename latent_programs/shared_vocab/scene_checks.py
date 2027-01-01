"""Share the same final measurements between live inference and the audit."""

from . import awning_shape, beacon_shape, company_shape, meal_shape, torso_fit
from .shape_search import insert_families


def refine(rows, size, gray, image, peaks, *, trace=False, gait_scan=None):
    """Use the same earlier claims to test every additional head."""
    figures = company_shape.detect(image, gray.shape, rows, size, peaks)
    fitted = torso_fit.fit(rows, size, gray.shape, image, trace=trace)
    updated = company_shape.insert(fitted, size, figures, trace=trace)
    objects = [
        *beacon_shape.detect(gray, image),
        *meal_shape.detect(gray),
        *awning_shape.detect(gray, image),
    ]
    from . import figure_shape, habitat_shape, herd2_shape

    previous = insert_families(updated, size, objects, trace=trace)
    if gait_scan is None:
        _, gait_scan = figure_shape.scan(image)
    votes = []
    extents = []
    upright = figure_shape.detect(
        image, gray.shape, previous, size, gait_scan, extents=extents, votes=votes
    )
    people = figure_shape.insert(previous, size, upright, trace=trace)
    groups = insert_families(people, size, herd2_shape.detect(gray, image), trace=trace)
    placed = habitat_shape.insert(
        groups, size, habitat_shape.detect(gray, image), trace=trace
    )
    from . import (
        panel_order,
        seatback_shape,
        serving_shape,
        visible_shapes,
        wayside_shape,
    )

    objects = [*serving_shape.detect(gray, image), *wayside_shape.detect(gray, image)]
    if trace:
        objects = [
            (score, parts, rule, {"method": "RGB rules", **details})
            for score, parts, rule, details in objects
        ]
    found = [*seatback_shape.detect(gray, image), *objects]
    aligned = panel_order.order(insert_families(placed, size, found, trace=trace), size)
    from . import (
        clustered_shape,
        flask_shape,
        junction_shape,
        peer_shape,
        proposal_checks,
        softtoy_shape,
        stroll_shape,
        tumbler_shape,
    )

    candidates = []
    windows = stroll_shape.measurements(
        image, gray.shape, aligned, size, candidates=candidates
    )
    measured = visible_shapes.refine(
        aligned, size, gray, image, trace=trace, upright_windows=windows
    )
    separate = [
        *tumbler_shape.detect(gray, image),
        *proposal_checks.supported(
            gray, junction_shape.detect(gray, image), softtoy_shape.detect(gray, image)
        ),
    ]
    previous = proposal_checks.place(measured, size, separate, trace=trace)
    people = peer_shape.detect(image, gray.shape, previous, size, windows)
    items = [*flask_shape.detect(gray), *clustered_shape.detect(gray, image)]
    placed = finish(previous, size, gray, people, items, trace=trace)

    from . import baking_shape, hands_shape, spines_shape
    from .room_rules import search_rgb

    # Use the same thumbnail rounding as the grayscale seam and arc searches.
    rgb = search_rgb(image) if image.shape[:2] != gray.shape else image
    repeated = [
        *spines_shape.detect(gray, rgb),
        *hands_shape.detect(gray, rgb),
        *baking_shape.detect(gray, image),
    ]
    previous = extend(placed, size, repeated, trace=trace)
    from . import paired_shape, vessel_shape

    people = paired_shape.detect(
        previous, size, gray.shape, gait_scan, extents, candidates
    )
    previous = complete(
        previous, size, gray, people, vessel_shape.detect(gray, image), trace=trace
    )
    from . import stacks_shape

    previous = context(
        previous, size, gray, rgb, stacks_shape.detect(gray, image), trace=trace
    )
    from . import coach_shape, platter_shape, sunshade_shape

    separate = [
        *coach_shape.detect(gray, image),
        *sunshade_shape.detect(gray, rgb),
    ]
    previous = discover(
        previous, size, separate, platter_shape.detect(gray, image), trace=trace
    )

    from . import console_shape, witness_shape

    people = witness_shape.detect(image, gray.shape, previous, size, windows)
    previous = revisit(
        previous,
        size,
        gray,
        rgb,
        people,
        console_shape.detect(gray, image),
        trace=trace,
    )

    from . import rider_shape

    previous = inspect_parts(
        previous, size, gray, rgb, rider_shape.detect(gray, image), trace=trace
    )
    from . import cycling_shape, pastry_shape, span_profile

    previous = verify_regions(
        previous,
        size,
        gray,
        rgb,
        span_profile.detect(gray),
        cycling_shape.detect(gray, rgb),
        pastry_shape.detect(gray, rgb),
        trace=trace,
    )

    from . import place_setting_shape, porthole_shape, sortie_shape

    previous = insert_repetitions(
        previous,
        size,
        porthole_shape.detect(gray),
        sortie_shape.detect(gray, image),
        place_setting_shape.detect(gray, rgb),
        trace=trace,
    )

    from . import canopy_ribs_shape, neck_row_shape

    previous = relations(
        previous,
        size,
        gray,
        rgb,
        canopy_ribs_shape.detect(gray, rgb),
        neck_row_shape.detect(gray, image),
        trace=trace,
    )

    from . import assembly_shape, recall_shape, traffic_row_shape, utensils_shape

    walkers = recall_shape.detect(
        previous, size, gray.shape, image, gait_scan, extents, votes, candidates, peaks
    )
    groups = assembly_shape.detect(gray, rgb, rows=previous, size=size)
    return recover(
        previous,
        size,
        gray.shape,
        walkers,
        groups,
        traffic_row_shape.detect(gray, rgb),
        utensils_shape.detect(gray, rgb),
        trace=trace,
    )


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
