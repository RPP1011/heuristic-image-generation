"""Localized object hypotheses from independent tests on the same luminance image."""

import cv2
import numpy as np

from . import (
    aircraft_shape,
    avian_shape,
    backrest_shape,
    baggage_shape,
    basin_shape,
    bed_shape,
    blade_shape,
    blinds_shape,
    book_rows,
    bunch_shape,
    car_shape,
    cup_shape,
    cycle_shape,
    display_shape,
    feline_parts,
    flock_shape,
    floor_shape,
    freight_shape,
    fruit_shape,
    giraffe_shape,
    hull_shape,
    interior_shape,
    key_shape,
    motor_shape,
    neck_shape,
    notebook_shape,
    octagon_shape,
    padded_shape,
    pantry_shape,
    parasol_shape,
    parcel_shape,
    plush_shape,
    produce_shape,
    profile_shape,
    racket_shape,
    raised_shape,
    range_shape,
    remote_shape,
    resting_shape,
    ring_shape,
    ripple_shape,
    root_shape,
    seat_profile,
    shelf_shape,
    signal_shape,
    sky_shape,
    stack_shape,
    stemware_shape,
    striped_shape,
    table_shape,
    timepiece_shape,
    umbrella_shape,
    utensil_shape,
    vehicle_shape,
    washbasin_shape,
    washer_shape,
    window_shape,
)

MARCH_RULE = "standing person with measured head, body edges and foot support"
SPINDLE_RULE = "spindles converging toward a cropped seat"
FELLOW_RULE = "separate upper body near an independently measured head"
FLANK_RULE = "local crown and bilateral contrast across the torso"
FINE_OUTLINE_RULE = (
    "higher-resolution head with matched group scale or independent support"
)
OUTLINE_RULE = "head with independent torso and surrounding edge comparisons"
PEDESTRIAN_RULE = "upright silhouette with separate head and ground support"
GATHER_RULE = "short upright silhouette with bilateral torso and leg edges"
DISTANT_RULE = "small upright crown with supported flanks and legs"
STANCE_RULE = "upright head with torso and stance or frame cut"
NEIGHBOR_RULE = "neighboring heads with independent shoulder support"
PROFILE_RULE = "local crown and shoulder comparisons"


def bottles(gray):
    yield from neck_shape.combined(gray)
    yield from shelf_shape.propose(gray)


def seats(gray):
    yield from backrest_shape.combined(gray)
    for score, parts in padded_shape.propose(gray):
        yield (
            score,
            parts,
            {"seat_rule": "seat over a pedestal with paired caster tips"},
        )
    for score, parts in seat_profile.propose(gray):
        # A row of slender uprights on a single rail. Use the generic
        # slat name when the supports are broader than a spindle.
        family = [parts[0]]
        for role, q in parts[1:]:
            width = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[2]))
            if np.ptp(q[:, 1]) >= 6 * width:
                role = "chair_spindle"
            family.append((role, q))
        yield score, family, {"seat_rule": SPINDLE_RULE}


def cars(gray):
    front = []
    for proposal in car_shape.propose(gray):
        front.append(proposal[1][0][1])
        yield proposal
    for score, parts in motor_shape.propose(gray):
        center = tuple(map(float, parts[0][1].mean(0)))
        if not any(
            cv2.pointPolygonTest(q.astype("f"), center, False) >= 0 for q in front
        ):
            yield (
                score,
                parts,
                {
                    "object_rule": "two hubs with tire edges, glazing and independent road contacts"
                },
            )


def bananas(gray):
    yield from fruit_shape.propose(gray)
    for score, parts in bunch_shape.propose(gray):
        yield (
            score,
            parts,
            {"object_rule": "separate curved ridges spreading from a common stem"},
        )


def umbrellas(gray):
    yield from umbrella_shape.propose(gray)
    for score, parts in parasol_shape.propose(gray):
        yield (
            score,
            parts,
            {"object_rule": "supported canopy facets or spokes around a shared hub"},
        )


RULES = {
    "giraffe": (
        giraffe_shape.propose,
        "irregular spots along a tapered neck with a projecting head",
    ),
    "wine_glass": (stemware_shape.propose, "paired bowl contours meeting a thin stem"),
    "stop_sign": (octagon_shape.propose, "octagonal border around four glyphs"),
    "zebra": (striped_shape.propose, "curved stripe field"),
    "toilet": (basin_shape.propose, "nested rim and drain or lid"),
    "clock": (timepiece_shape.propose, "elliptical dial with radial marks and hands"),
    "keyboard": (
        key_shape.propose,
        "repeated keycaps in several rows within a projected casing",
    ),
    "traffic_light": (
        signal_shape.propose,
        "aligned lenses, visor row or lit aperture on a vertical signal housing",
    ),
    "sky": (sky_shape.search, "open region above a continuous skyline"),
    "horizontal_slats": (
        blinds_shape.propose,
        "regular horizontal slats with common endpoints",
    ),
    "window": (window_shape.propose, "enclosing frame with supported pane divisions"),
    "bowl": (
        table_shape.combined,
        "elliptical lip over a tapering body or supported by an interior band",
    ),
    "cat": (feline_parts.propose, "aligned face with paired ear flanks"),
    "bus": (vehicle_shape.propose, "projected uprights with a shared roof and glazing"),
    "oven": (range_shape.ovens, "supported appliance panels, glazing or control row"),
    "remote": (remote_shape.propose, "keypad and elongated casing"),
    "person": (profile_shape.propose, PROFILE_RULE),
    "sheep": (flock_shape.propose, "arched back above a supported flank"),
    "wall": (
        interior_shape.combined,
        "room corner or exposed wall around an inset frame",
    ),
    "sink": (washbasin_shape.propose, "compact drain within a supported basin rim"),
    "control_panel": (
        range_shape.panels,
        "repeated dials between continuous panel edges",
    ),
    "teddy_bear": (plush_shape.propose, "round ear arcs and paired facial marks"),
    "banana": (bananas, "tapering crescent or fan of lobes"),
    "parcel": (
        parcel_shape.propose,
        "shared face edge, projected flap and strip of marks",
    ),
    "resting_cat": (
        resting_shape.propose,
        "paired lids or snout stripe with ear flanks",
    ),
    "airplane": (aircraft_shape.propose, "fuselage with transverse appendages"),
    "washing_machine": (
        washer_shape.propose,
        "door rim and glass in a supported cabinet",
    ),
    "laptop": (
        notebook_shape.propose,
        "hinged display above a projecting keyboard deck",
    ),
    "bottle": (
        bottles,
        "neck with flanks, aligned shoulders or repeated bounded labels",
    ),
    "chair": (
        seats,
        "slatted back with paired rails or neighboring seats and supports",
    ),
    "umbrella": (
        umbrellas,
        "adjacent tapered canopy arcs over narrow supports",
    ),
    "book_group": (
        book_rows.propose,
        "shelf lips beneath dissimilar rows of upright spines",
    ),
    "bicycle": (
        cycle_shape.propose,
        "open tire rings with hubs, inward supports and a line between them",
    ),
    "cup": (
        cup_shape.propose,
        "tapered body beside a bowed handle or elliptical lip with supporting rings or neighbor",
    ),
    "orange": (
        produce_shape.propose,
        "round fruit with converging edge normals and independent neighboring contacts",
    ),
    "tv": (
        display_shape.propose,
        "inset screen with matching edge profiles on a casing",
    ),
    "bird": (
        avian_shape.propose,
        "raised crown and tapered tail with bill above measured flank",
    ),
    "dining_table": (
        table_shape.propose,
        "exposed supporting plane under distinct place settings",
    ),
    "car": (
        cars,
        "road contact beneath a glazed cabin and opposed lamp edges",
    ),
    "book": (
        stack_shape.combined,
        "separate seams with supported spine ends along a common shelf",
    ),
    "floor": (
        floor_shape.propose,
        "uprights meeting a shared base or two receding room edges",
    ),
    "bed": (bed_shape.propose, "mattress beneath a supported rail and pillow crest"),
    "tennis_racket": (
        racket_shape.propose,
        "strung hoop with fork and projecting handle",
    ),
    "water": (
        ripple_shape.propose,
        "repeated crests and troughs spanning adjacent bands",
    ),
    "train": (
        freight_shape.propose,
        "converging roof and track with a supported sill or repeated wagon texture",
    ),
    "refrigerator": (
        pantry_shape.propose,
        "stacked doors with aligned side rails and a shared divider",
    ),
    "boat": (hull_shape.propose, "low continuous hull between rippled surfaces"),
    "suitcase": (baggage_shape.propose, "grip joining paired rails to a wider case"),
    "donut": (
        ring_shape.propose,
        "separate rings with enclosed openings and a shared scale",
    ),
    "carrot": (
        root_shape.propose,
        "neighboring tapered roots with paired edges and rounded profiles",
    ),
    "knife": (
        blade_shape.propose,
        "aligned handles in a rack or a riveted handle with a tapered blade",
    ),
    "fork": (
        utensil_shape.propose,
        "four separated tines terminating at a common neck",
    ),
}
FORMS = {
    "motorcycle": "metal",
    "cabinet_door": "wood",
    "door_knob": "metal",
    "cargo_rack": "metal",
    "cabin_window": "navy",
    "jet_engine": "metal",
    "engine_intake": "navy",
    "dish": "clay",
    "dish_rim": "paper",
    "shelf": "wood",
    "picture_frame": "frame",
    "bookcase": "wood",
    "shelving": "wood",
    "picture": "frame",
    "window_blinds": "clay",
    "curtain": "fabric",
    "window_mullion": "frame",
    "window_sill": "slab",
    "spoon": "metal",
    "sports_ball": "paper",
    "suitcase": "navy",
    "suitcase_handle": "metal",
    "suitcase_rail": "metal",
    "donut": "clay",
    "knife": "metal",
    "carrot": "gold",
    "chair_spindle": "wood",
    "cargo_door": "frame",
    "freight_car": "navy",
    "train": "metal",
    "train_window": "navy",
    "train_undercarriage": "frame",
    "refrigerator": "metal",
    "upper_door": "paper",
    "lower_door": "paper",
    "door_divider": "frame",
    "adjacent_panel": "metal",
    "keycap": "paper",
    "fork": "metal",
    "fork_tine": "metal",
    "utensil_handle": "metal",
    "water": "panel",
    "boat": "wood",
    "hull": "bark",
    "car": "metal",
    "windshield": "navy",
    "dining_table": "wood",
    "bed": "fabric",
    "headboard": "wood",
    "footboard": "wood",
    "pillow": "paper",
    "giraffe": "hide",
    "giraffe_neck": "hide",
    "giraffe_head": "clay",
    "wine_glass": "metal",
    "glass_rim": "paper",
    "glass_bowl": "panel",
    "glass_stem": "paper",
    "glass_foot": "metal",
    "bird": "hide",
    "bird_head": "bark",
    "bird_beak": "gold",
    "bird_leg": "wood",
    "tennis_racket": "frame",
    "racket_strings": "panel",
    "racket_throat": "frame",
    "racket_handle": "wood",
    "tv": "frame",
    "cup": "clay",
    "plate": "paper",
    "cup_rim": "paper",
    "cup_opening": "bark",
    "cup_handle": "clay",
    "bicycle": "metal",
    "wheel": "frame",
    "chair": "wood",
    "chair_back": "wood",
    "chair_slat": "wood",
    "seat": "fabric",
    "chair_leg": "wood",
    "umbrella": "fabric",
    "kite": "fabric",
    "umbrella_panel": "fabric",
    "umbrella_shaft": "metal",
    "caster": "frame",
    "book": "paper",
    "floor": "wood",
    "book_group": "paper",
    "book_row": "paper",
    "airplane": "metal",
    "aircraft_wing": "paper",
    "tail_fin": "blue",
    "washing_machine": "paper",
    "washing_machine_door": "metal",
    "washing_machine_window": "navy",
    "parcel": "wood",
    "parcel_flap": "clay",
    "shipping_label": "paper",
    "closed_eye": "detail",
    "bottle": "hide",
    "bottle_cap": "metal",
    "bottle_neck": "bark",
    "bottle_label": "paper",
    "control_panel": "metal",
    "stove_knob": "frame",
    "teddy_bear": "hide",
    "bear_head": "clay",
    "nose": "bark",
    "banana": "gold",
    "sheep": "paper",
    "sheep_leg": "clay",
    "wall": "plaster",
    "building": "plaster",
    "sink": "clay",
    "sink_drain": "detail",
    "sink_basin": "metal",
    "bus": "blue",
    "bus_window": "panel",
    "microwave": "metal",
    "microwave_window": "navy",
    "oven": "metal",
    "oven_window": "navy",
    "oven_door": "frame",
    "remote": "frame",
    "remote_button": "metal",
    "remote_keypad": "detail",
    "person": "fabric",
    "person_head": "skin",
    "leg": "navy",
    "window": "frame",
    "window_pane": "panel",
    "bowl": "clay",
    "bowl_rim": "paper",
    "bowl_interior": "navy",
    "signal_lens": "paper",
    "signal_visor": "detail",
    "monitor_stand": "metal",
    "orange": "gold",
    "cat": "hide",
    "cat_head": "hide",
    "ear": "bark",
    "eye": "detail",
    "stop_sign": "oxblood",
    "sky": "panel",
    "horizontal_slats": "paper",
    "traffic_light": "frame",
    "clock": "frame",
    "clock_face": "paper",
    "clock_hand": "detail",
    "laptop": "metal",
    "display": "panel",
    "laptop_keyboard": "frame",
    "keyboard": "frame",
    "zebra": "inset",
    "zebra_leg": "detail",
    "toilet": "clay",
    "toilet_rim": "paper",
    "toilet_opening": "detail",
    "toilet_lid": "inset",
    "toilet_drain": "frame",
    "toilet_base": "slab",
    "toilet_bowl": "inset",
    "footrest": "paper",
}


def verified(gray, name, parts):
    if name == "toilet" and not (
        basin_shape.verify(gray, parts) and raised_shape.verified(gray, parts)
    ):
        return []
    return parts


DEFAULT_NAMES = (
    "stop_sign",
    "zebra",
    "toilet",
    "clock",
    "traffic_light",
    "sky",
    "horizontal_slats",
    "window",
    "bowl",
    "cat",
    "bus",
    "oven",
    "remote",
    "person",
    "sheep",
    "wall",
    "sink",
    "control_panel",
    "teddy_bear",
    "banana",
    "parcel",
    "resting_cat",
    "airplane",
    "washing_machine",
    "laptop",
    "bottle",
    "chair",
    "umbrella",
    "book_group",
    "book",
    "floor",
    "bicycle",
    "cup",
    "orange",
    "tv",
    "bird",
    "tennis_racket",
    "giraffe",
    "wine_glass",
    "dining_table",
    "car",
    "bed",
    "water",
    "boat",
    "donut",
    "suitcase",
    "knife",
    "carrot",
    "fork",
    "train",
    "refrigerator",
    "keyboard",
)


def enabled(name, children):
    # Preserve only complete families that were verified from the image.
    if name == "clock":
        return "clock_face" in children
    if name in ("laptop", "tv"):
        return "display" in children
    return (name in DEFAULT_NAMES or name == "cat_head") and (
        name != "toilet"
        or "toilet_drain" in children
        or {"toilet_lid", "toilet_opening"}.issubset(children)
    )


def redundant_walls(rows):
    """Suppress a second outline when an earlier wall already contains it."""
    regions = [
        (i, np.asarray(q, "f"))
        for i, (p, q, _) in enumerate(rows)
        if p.get("role") == "wall"
    ]
    if len(regions) < 2:
        return
    # Test in normalized coordinates so whole-room and audit scaling agree.
    factor = 256 / max(1, max(q.max() for _, q in regions))
    union = np.zeros((257, 257), "u1")
    for i, q in regions:
        mask = cv2.fillPoly(np.zeros_like(union), [np.rint(q * factor).astype("i4")], 1)
        if (mask & union).sum() > 0.80 * mask.sum():
            yield i
        else:
            union |= mask


def generic_panels(rows, roots, excluded):
    """Drop an anonymous frame if a device already explains the same surface.

    Compare against both the screen and its casing. A wide wall panel behind
    a small screen and an adjacent unrecognized picture should survive.
    """
    screens = [
        cv2.convexHull(np.asarray(q, "f"))
        for j, (part, q, _) in enumerate(rows)
        if roots[j] not in excluded
        and part.get("role") in ("display", "tv")
        and len(q) >= 3
    ]
    if not screens:
        return
    for i, (part, q, _) in enumerate(rows):
        if part.get("role") or part.get("form") != "panel" or "parent" in part:
            continue
        outline = cv2.convexHull(np.asarray(q, "f"))
        for screen in screens:
            covered, _ = cv2.intersectConvexConvex(outline, screen)
            union = cv2.contourArea(outline) + cv2.contourArea(screen) - covered
            if union > 0 and covered >= 0.55 * union:
                yield i
                break


def partial_chairs(rows, roots):
    """Resolve competing backrests using the extent of each whole family."""
    partial = []
    full = []
    for j, (p, _, trace) in enumerate(rows):
        if p.get("role") != "chair":
            continue
        rule = trace.get("rule") if isinstance(trace, dict) else trace
        if rule == "convergent backrest slats":
            partial.append(j)
        if rule == SPINDLE_RULE:
            full.append(j)
    if not partial or not full:
        return
    bounds = {}
    for j in partial + full:
        poly = np.vstack([np.asarray(rows[i][1]) for i, r in roots.items() if r == j])
        bounds[j] = poly.min(0), poly.max(0)
    for j in partial:
        a, b = bounds[j]
        if any(
            np.maximum(
                0, np.minimum(b, bounds[k][1]) - np.maximum(a, bounds[k][0])
            ).prod()
            > 0.65 * (b - a).prod()
            for k in full
        ):
            yield j


def family_order(rows, rejected=()):
    """Reserve earlier foreground support when a second torso overlaps it."""
    roots = {}
    for i, (part, _, _) in enumerate(rows):
        roots[i] = roots[part["parent"]] if "parent" in part else i
    cats = [
        np.asarray(q, "f")
        for p, q, _ in rows
        if p.get("role") == "cat_head" and len(q) >= 3
    ]
    excluded = set(redundant_walls(rows)) | set(rejected)
    excluded.update(partial_chairs(rows, roots))
    excluded.update(generic_panels(rows, roots, excluded))
    # A multi-dial case can mimic a head over shoulders. Require two measured
    # faces with their centers inside that same proposed upper body.
    faces = [
        np.asarray(q, "f")
        for p, q, _ in rows
        if p.get("role") == "clock_face" and len(q) >= 3
    ]
    if len(faces) >= 2:
        for j, (p, poly, t) in enumerate(rows):
            rule = t.get("rule") if isinstance(t, dict) else t
            if p.get("role") != "person" or rule not in (
                STANCE_RULE,
                MARCH_RULE,
                OUTLINE_RULE,
                FINE_OUTLINE_RULE,
                FLANK_RULE,
                FELLOW_RULE,
            ):
                continue
            body = np.asarray(poly, "f")
            width = np.ptp(body[:, 0])
            if (
                sum(
                    np.ptp(face, axis=0).max() > 0.3 * width
                    and cv2.pointPolygonTest(
                        body, tuple(map(float, face.mean(0))), False
                    )
                    >= 0
                    for face in faces
                )
                >= 2
            ):
                excluded.add(j)
    if cats:
        # A small closed patch centered on a verified face can look like
        # a distant person's head. Only reject a geometrically nested claim.
        for i, (part, q, _) in enumerate(rows):
            if part.get("role") != "person_head" or len(q) < 3:
                continue
            shape = np.asarray(q, "f")
            if any(
                np.ptp(shape[:, 0]) < 0.5 * np.ptp(cat[:, 0])
                and cv2.pointPolygonTest(cat, tuple(map(float, shape.mean(0))), False)
                >= 0
                for cat in cats
            ):
                excluded.add(roots[i])
    order = [i for i, r in roots.items() if r not in excluded]
    people = [i for i in order if rows[roots[i]][0].get("role") == "person"]

    def foreground(i):
        trace = rows[roots[i]][2]
        name = trace.get("rule") if isinstance(trace, dict) else trace
        if name == MARCH_RULE:
            return -8
        if name == FELLOW_RULE:
            return -7
        if name == FLANK_RULE:
            return -6
        if name == FINE_OUTLINE_RULE:
            return -5
        if name == OUTLINE_RULE:
            return -4
        if name == PEDESTRIAN_RULE:
            return -3
        if name == GATHER_RULE:
            return -2
        if name == DISTANT_RULE:
            return -1
        return (
            0
            if name in (NEIGHBOR_RULE, STANCE_RULE)
            else 1
            if name == PROFILE_RULE
            else 2
        )

    # Reorder only within the slots already claimed by person families.
    occupied = set(people)
    ranked = iter(sorted(people, key=foreground))
    return [next(ranked) if i in occupied else i for i in order]


def layer(rows, rejected=()):
    """Place distant surfaces behind existing pieces, preserving parent IDs."""

    def depth(i):
        part = rows[i][0]
        owner = part.get("parent", i)
        if rows[owner][0].get("role") in ("bed", "dining_table"):
            return 2.25
        # The full side of a vessel is behind a separately fitted rider.
        # Keep its child hull with the shell during both edits and occlusion.
        if rows[owner][0].get("role") == "boat":
            return 2.4
        if rows[owner][0].get("role") == "tv":
            return 2.5
        # A provisional shoulder fit extrapolates through the lower torso.
        # Preserve the foreground outlines of separately measured objects.
        trace = rows[owner][2]
        rule = trace.get("rule") if isinstance(trace, dict) else trace
        if rule == MARCH_RULE:
            return 2.65
        if rule == FELLOW_RULE:
            return 2.7
        if rule == FLANK_RULE:
            return 2.75
        return {
            "sky": -1,
            "water": -0.5,
            "floor": 0.5,
            "wall": 0,
            "window": 1,
            "window_pane": 1,
            "horizontal_slats": 2,
        }.get(part.get("role"), 3)

    order = sorted(family_order(rows, rejected), key=depth)
    return reindex(rows, order)


def reindex(rows, order):
    """Permute whole families and reconnect each child to its owner."""
    if len(rows) == len(order) and all(i == j for i, j in enumerate(order)):
        return rows
    new_index = {old: i for i, old in enumerate(order)}
    result = []
    for i in order:
        part, poly, trace = rows[i]
        if "parent" in part:
            part = {**part, "parent": new_index[part["parent"]]}
        result.append((part, poly, trace))
    return result


def duplicate_chair(rows, anchor):
    from .shape_search import already_present

    outlines = [(p, np.asarray(q), t) for p, q, t in rows]
    return already_present(outlines, "chair", np.asarray(anchor))


def duplicate_person(rows, anchor):
    """Check a head against prior roots in the same camera coordinate system."""
    from .shape_search import already_present

    people = [(p, np.asarray(q), t) for p, q, t in rows]
    return already_present(people, "person", np.asarray(anchor))


def search(native, items, names=None, *, broad=False, head_peaks=None):
    """Add intact families, reserving room for earlier paths regardless of class."""
    use_default = names is None
    if use_default:
        names = DEFAULT_NAMES
    h, w = native.shape
    if min(h, w) < 24 or min(h, w) < 0.15 * max(h, w):
        return {}
    gray = cv2.resize(
        native,
        None,
        fx=160 / max(h, w),
        fy=160 / max(h, w),
        interpolation=cv2.INTER_AREA if max(h, w) >= 160 else cv2.INTER_LINEAR,
    )
    scale = items.size / gray.shape[1::-1]
    totals = {}
    water = None
    measured = False
    for name in names:
        detect, rule = RULES[name]
        totals[name] = 0
        if name in ("water", "boat"):
            if not measured:
                water = ripple_shape.combined(gray)
                measured = True
            options = () if water is None else detect(gray, water=water)
        elif name == "person" and head_peaks is not None:
            a, b = profile_shape.tables()
            peaks = profile_shape.candidates(
                gray, b + 0.35 * a, minimum=3.45, limit=None
            )
            head_peaks.extend(peaks)
            options = detect(gray, peaks=peaks)
        else:
            options = (
                detect(gray, broad=True) if broad and name == "clock" else detect(gray)
            )
        for score, parts, *details in options:
            if not broad:
                parts = verified(gray, name, parts)
                if not parts:
                    continue
            if use_default and not enabled(name, [item[0] for item in parts[1:]]):
                continue
            if len(items.rows) + len(parts) > 96:
                continue
            if name == "resting_cat":
                head = next(q for role, q, *_ in parts if role == "cat_head") * scale
                if any(
                    p.get("role") == "cat_head"
                    and np.linalg.norm(head.mean(0) - q.mean(0))
                    < 0.6 * max(np.ptp(head[:, 0]), np.ptp(q[:, 0]))
                    for p, q, _ in items.rows
                ):
                    continue
            if parts[0][0] != name and not (
                name in ("cat", "resting_cat") and parts[0][0] in ("cat", "cat_head")
            ):
                raise ValueError("Inconsistent object family")
            if name == "person" and duplicate_person(items.rows, parts[1][1] * scale):
                continue
            if (
                name == "chair"
                and not (details and details[0].get("seat_rule") == SPINDLE_RULE)
                and duplicate_chair(items.rows, parts[0][1] * scale)
            ):
                continue
            ids = []
            for j, (role, poly, *link) in enumerate(parts):
                # A third field selects an earlier local parent. Unspecified
                # children attach to the root, as in the flat proposals.
                parent = link[0] if link else 0
                if link and not 0 <= parent < j:
                    raise ValueError("Part requires an earlier parent")
                if j and ids[parent] is None:
                    ids.append(None)
                    continue
                if not 3 <= len(poly) <= 12 or not np.isfinite(poly).all():
                    raise ValueError("Invalid object outline")
                key = items.add(
                    role,
                    FORMS[role],
                    poly * scale,
                    details[0].get(
                        "object_rule",
                        details[0].get("seat_rule", details[0].get("sky_rule", rule)),
                    )
                    if details
                    else rule,
                    ids[parent] if j else None,
                    **(details[0] if details and j == 0 else {}),
                    fit=round(float(score), 5),
                    uncertain=True,
                )
                ids.append(key)
                if j == 0:
                    if key is None:
                        break
                    totals[name] += 1
    return totals
