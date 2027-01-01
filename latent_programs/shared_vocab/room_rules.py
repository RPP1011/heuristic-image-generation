"""RGB-only part hypotheses. All distances use a longest side of 640 pixels."""

import itertools

import cv2
import numpy as np

from .frames import segments


def grow(mask, radius):
    k = 2 * abs(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    op = cv2.dilate if radius > 0 else cv2.erode
    return op(mask.astype("u1"), kernel).astype(bool)


def opened(mask, radius):
    return grow(grow(mask, -radius), radius)


def components(mask, min_area, limit=32):
    """Largest connected point sets, with no assumption that a subject is central."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    for i in np.argsort(-stats[1:, 4])[:limit] + 1:
        x, y, w, h, area = stats[i]
        if area < min_area:
            break
        yy, xx = np.where(labels[y : y + h, x : x + w] == i)
        yield np.column_stack([xx + x, yy + y]).astype("i4")


def polygon(points, hull=False):
    """Fit a bounded contour to a single connected component."""
    if hull:
        contour = cv2.convexHull(points)
    else:
        origin = points.min(axis=0)
        x, y = (points - origin).T
        mask = np.zeros((int(y.max() + 1), int(x.max() + 1)), "u1")
        mask[y, x] = 1
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) + origin
    epsilon = 0.7
    while True:
        poly = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(poly) <= 12:
            return poly + 0.5
        epsilon *= 1.2


def folds(gray):
    """Find two curtains by a common suspension edge, repeated folds and a lighter gap."""
    h, w = gray.shape
    runs = []
    for line in segments(gray):
        (x, y), (a, b) = sorted(line, key=lambda p: p[1])
        if y > 0.04 * h or b - y < 0.06 * h or abs(a - x) > 0.18 * (b - y):
            continue
        runs.append((float(x - y * (a - x) / (b - y)), float(a), float(b)))
    groups = []
    for run in sorted(runs):
        if not groups or run[0] - groups[-1][-1][0] > 0.036 * w:
            groups.append([])
        if not groups[-1] or run[0] - groups[-1][-1][0] > 2:
            groups[-1].append(run)
    banks = []
    for group in groups:
        if len(group) < 4:
            continue
        x, a, b = np.array(group).T
        if not 0.035 * w < np.ptp(x) < 0.34 * w:
            continue
        # Short folds can end on a nearer object. Estimate the visible drop
        # from long edges in the same bank.
        bottom = np.max(b)
        shift = np.median((a - x) / b) * bottom
        left, right = x.min(), x.max()
        shape = np.array(
            [[left, 0], [right, 0], [right + shift, bottom], [left + shift, bottom]]
        )
        banks.append((shape, len(group)))
    for (left, n), (right, m) in itertools.pairwise(banks):
        x, l = int(left[0, 0]), int(left[1, 0])
        r, b = int(right[0, 0]), int(right[1, 0])
        if not 0.04 * w < r - l < 0.58 * w or x < 0 or b > w:
            continue
        strip = gray[: max(1, int(min(left[2, 1], right[2, 1]) * 0.55))]
        delta = strip[:, l:r].mean() - max(strip[:, x:l].mean(), strip[:, r:b].mean())
        if delta > 8:
            yield left, n
            yield right, m
            return


def corner(gray, plane):
    """A persistent vertical step within a smooth field can divide two walls."""
    h = gray.shape[0]
    smooth = cv2.GaussianBlur(gray.astype("f"), (3, 3), 0.65)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0) / 8
    edges = (np.abs(dx) > 2.4) & grow(plane, -6)
    lines = cv2.HoughLinesP(
        edges.astype("u1"),
        1,
        np.pi / 180,
        threshold=16,
        minLineLength=round(h * 0.08),
        maxLineGap=5,
    )
    if lines is None:
        return None
    best = None
    for x, y, a, b in lines.reshape(-1, 4):
        if min(y, b) > 0.08 * h or abs(a - x) > 0.18 * abs(b - y) or y == b:
            continue
        slope = (a - x) / (b - y)
        if best is None or abs(b - y) > best[0]:
            best = (int(abs(b - y)), float(x - y * slope), float(slope))
    return best


def walls(gray, smooth, free, items, report, frames):
    h, w = gray.shape
    plane = opened((smooth < 1.3) & free, 3)
    # Only broad upper regions, with boundaries from apertures or occluding objects.
    planes = [
        p
        for p in components(plane, h * w * 0.045)
        if p[:, 1].min() < 0.02 * h
        and np.ptp(p[:, 0]) > 0.2 * w
        and np.ptp(p[:, 1]) > 0.15 * h
    ]
    report["upper_planes"] = len(planes)
    if not planes:
        return
    for points in planes[:3]:
        if np.ptp(points[:, 1]) > 0.9 * h:
            continue
        inside = np.zeros_like(free)
        inside[tuple(points[:, ::-1].T)] = True
        seam = corner(gray, inside)
        # A wall can surround a frame. A smooth field next to, or above,
        # an unrelated rectangle is not enough to infer an interior.
        if not report["fold_counts"] and not any(
            points[:, 0].min() < q[:, 0].mean() < points[:, 0].max()
            and points[:, 1].max() > q[:, 1].mean()
            for q in frames
        ):
            continue
        parts = [points]
        if seam:
            length, x, slope = seam
            side = points[:, 0] < x + points[:, 1] * slope
            if min(side.sum(), (~side).sum()) > 0.015 * h * w:
                parts = [points[side], points[~side]]
                report["corner_run"] = length
        for part in parts:
            items.add(
                "wall",
                "plaster" if len(items.rows) == 0 else "clay",
                polygon(part, True),
                "upper plane",
                support_pixels=len(part),
                corner_split=len(parts) > 1,
            )


def stem(gray, crown):
    """Continue the canopy along a narrow pair of parallel edges below it."""
    x, y, w, h = cv2.boundingRect(crown)
    sides = []
    for line in segments(gray):
        (a, t), (b, d) = sorted(line, key=lambda p: p[1])
        if abs(b - a) > 0.24 * (d - t) or not x + 0.2 * w < a < x + 0.8 * w:
            continue
        if not y + 0.75 * h < t < y + 1.25 * h or d < y + 1.12 * h:
            continue
        # The edge must point back into an occupied column in the crown.
        if not crown[y + int(0.55 * h) :, int(a)].any():
            continue
        slope = (b - a) / (d - t)
        sides.append((float(slope), float(a - slope * t), float(t), float(d)))
    for m, k, t, d in sides:
        for u, l, start, end in sides:
            top, bottom = max(start, t), min(end, d)
            if abs(u - m) > 0.12 or bottom - top < h * 0.13:
                continue
            if not 0.02 * w < (u - m) * top + l - k < 0.11 * w:
                continue
            a = int(m * top + k)
            if not 0 <= a < gray.shape[1]:
                continue
            seen = np.flatnonzero(crown[:, a])
            if not len(seen) or top - seen[-1] > 0.3 * h:
                continue
            top = min(top, float(seen[-1]))
            if (u - m) * bottom + l - k > 1:
                return np.array(
                    [
                        [m * top + k, top],
                        [u * top + l, top],
                        [u * bottom + l, bottom],
                        [m * bottom + k, bottom],
                    ]
                )
    return None


def plants(rgb, gray, free, items, report):
    """A canopy needs separated green lobes and a branching outline outside panels."""
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    green = (g > 1.06 * r) & (g > 1.22 * b) & (g > 16) & free
    report["canopies"] = []
    for points in components(grow(green, 3) & free, gray.size * 0.008, limit=6):
        width, height = np.ptp(points, axis=0)
        if min(width, height) < 36 or max(width, height) > max(gray.shape) * 0.6:
            continue
        seed = np.zeros_like(free)
        seed[tuple(points[:, ::-1].T)] = True
        # Branches go dark in silhouette. Only bridge to connected dark twigs
        # in a neighborhood of the leaf group, never through a picture frame.
        limit = np.median(gray[seed & green])
        near = grow(seed, round(0.28 * min(width, height)))
        tree = grow(grow(near & ((gray < limit + 50) | green) & free, 3), -3) & free
        candidate = max(
            components(tree, len(points) * 0.4),
            key=lambda p: seed[tuple(p[:, ::-1].T)].sum(),
            default=None,
        )
        if candidate is None:
            continue
        crown = np.zeros_like(gray)
        crown[tuple(candidate[:, ::-1].T)] = 1
        contours, _ = cv2.findContours(
            crown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if not area:
            continue
        solidity = len(candidate) / area
        # Count separated tips projecting beyond the thick interior.
        tips = crown.astype(bool) & ~grow(grow(crown, -6), 7)
        count = sum(1 for _ in components(tips, 14))
        stats = {"tips": count, "solidity": round(float(solidity), 3)}
        report["canopies"].append(stats)
        if count >= 4 and 0.32 < solidity < 0.88:
            branch = stem(gray, crown)
            plant = items.add(
                "plant" if branch is not None else "canopy",
                "pine",
                polygon(candidate),
                "lobed canopy",
                uncertain=branch is None,
                **stats,
            )
            if branch is not None:
                items.add(
                    "branch", "bark", branch, "parallel edges below canopy", plant
                )


def axis(points):
    """Principal direction, ends and effective width of a connected strip."""
    center = points.mean(axis=0)
    direction = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    projection = (points - center) @ direction
    length = np.ptp(projection)
    ends = center + np.array([projection.min(), projection.max()])[:, None] * direction
    return direction, ends, length, len(points) / length


def distance(points, point):
    return np.linalg.norm(points - point, axis=1).min()


def limbs(warm, cloth, report):
    """A narrow exposed limb must join a larger sleeve at one end and a hand at the other."""
    report.update(strips=0, sleeve_contacts=0, aligned_hands=0)
    for arm in warm:
        _direction, ends, length, width = axis(arm)
        if width < 9 or not 1.65 < length / width < 4.9:
            continue
        report["strips"] += 1
        for wrist, elbow in [ends, ends[::-1]]:
            u = (wrist - elbow) / length
            side = np.array([-u[1], u[0]])
            for sleeve in cloth:
                if (
                    len(sleeve) < len(arm) * 1.4
                    or distance(sleeve, elbow) > width * 0.6
                ):
                    continue
                # The garment must continue the arm beyond the proximal joint.
                if (elbow - sleeve.mean(0)) @ u < width * 0.35:
                    continue
                report["sleeve_contacts"] += 1
                for hand in warm:
                    if not 0.075 < len(hand) / len(arm) < 0.75:
                        continue
                    delta = (hand.mean(0) - wrist) / width
                    if (
                        not 0.2 < delta @ u < 1.65
                        or abs(delta @ side) > 0.65
                        or distance(hand, wrist) > 0.65 * width
                    ):
                        continue
                    if abs(axis(hand)[0] @ u) < 0.55:
                        continue
                    report["aligned_hands"] += 1
                    yield arm, sleeve, hand, wrist, u, width


def wristband(rgb, arm, hand, wrist, u, width, report):
    """An independent check for a narrow transverse band spanning the hand/arm joint."""
    # A highlight alone is insufficient. It must touch both segments and
    # cross the limb rather than run along it.
    h, w = rgb.shape[:2]
    left, top = np.maximum(0, np.floor(wrist - 1.25 * width).astype(int))
    right, bottom = np.minimum([w, h], np.ceil(wrist + 1.25 * width).astype(int))
    cut = rgb[top:bottom, left:right].astype("f")
    tone = np.median([np.median(rgb[tuple(p[:, ::-1].T)]) for p in (arm, hand)])
    bright = (cut.min(2) > 0.55 * cut.max(2)) & (cut.mean(2) > max(45, 1.7 * tone))
    for points in components(bright, max(7, width**2 * 0.035)):
        points = points + [left, top]
        v, _, length, thickness = axis(points)
        if not 0.45 < length / width < 1.7 or length < 2 * thickness:
            continue
        if abs(u @ v) > np.cos(np.pi / 4) or distance(points, wrist) > 0.4 * width:
            continue
        # Require adjacency to both parts along the actual bright component.
        contact = [
            float(min(distance(part, p) for p in points)) for part in (arm, hand)
        ]
        if max(contact) > 0.35 * width:
            continue
        report["transverse_band"] = True
        # Follow adjacent weaker pixels of the same strip, limiting the
        # extension to a small fraction of the observed limb width.
        seed = np.zeros_like(bright)
        seed[tuple((points - [left, top])[:, ::-1].T)] = True
        nearby = grow(seed, max(1, round(width * 0.1)))
        weaker = (cut.max(2) - cut.min(2) < 0.7 * cut.max(2)) & (cut.mean(2) > tone)
        points = np.column_stack(np.where(seed | (nearby & weaker)))[:, ::-1] + [
            left,
            top,
        ]
        return points.astype("i4"), {
            "cross_angle_deg": round(float(np.degrees(np.arccos(abs(u @ v)))), 1),
            "contact_gaps": np.round(contact, 2).tolist(),
            "uncertain": True,
        }
    return None


def lap(garment, warm, sleeve, arm, hand, width):
    """Seek a second piece of clothing between a rounded knee and the upper garment."""
    for patch in components(opened(garment, 1), len(arm) * 0.25):
        if not len(patch) < len(sleeve) or distance(patch, sleeve.mean(0)) > 3 * width:
            continue
        center = patch.mean(0)
        delta = (arm.mean(0) - center) / width
        if not 0.55 < delta[1] < 3 or abs(delta[0]) > 2:
            continue
        for knee in warm:
            if (
                knee is hand
                or knee is arm
                or not 0.2 * len(arm) < len(knee) < 1.5 * len(arm)
            ):
                continue
            joint = knee.mean(0)
            if (
                abs(joint[1] - center[1]) > width
                or distance(patch, joint) > 1.5 * width
            ):
                continue
            if np.linalg.norm(joint - hand.mean(0)) > 2.5 * width:
                continue
            if (
                distance(knee, center) > 2.5 * width
                or (joint - center) @ (sleeve.mean(0) - center) > 0
            ):
                continue
            _, _, length, thickness = axis(knee)
            if length / thickness < 2.6:
                return patch, knee
    return None


def partial_figure(rgb, free, items, report):
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    # These gates propose material regions only. Wood often passes the first
    # gate and cast shadows the second. Neither supplies a label on its own.
    warm_mask = (r > 1.5 * g) & (g > 0.85 * b) & (r > 30) & (b < 0.62 * r) & free
    garment = (r < 30) & (g < 30) & (b < 50) & (b >= 0.9 * r) & free
    cloth = list(components(opened(garment, 2), 500))
    report["body"] = stats = {
        "partial_person": False,
        "transverse_band": False,
        "passes": [],
    }
    for mask in (warm_mask, warm_mask & (r > 1.75 * g) & (r > 40)):
        attempt = {}
        stats["passes"].append(attempt)
        warm = list(components(opened(mask, 2), 70))
        for arm, sleeve, hand, wrist, u, width in limbs(warm, cloth, attempt):
            band = wristband(rgb, arm, hand, wrist, u, width, stats)
            lower = lap(garment, warm, sleeve, arm, hand, width)
            if band is None and lower is None:
                continue
            stats["partial_person"] = True
            person = items.add(
                "person",
                "navy",
                polygon(sleeve),
                "sleeve and arm with wrist or lap evidence",
                contact=round(float(distance(sleeve, wrist - u * len(arm) / width)), 2),
            )
            if lower is not None:
                patch, knee = lower
                items.add(
                    "clothing",
                    "frame",
                    polygon(patch, True),
                    "lap between knee and sleeve",
                    person,
                )
                items.add(
                    "knee",
                    "skin",
                    polygon(knee, True),
                    "rounded contact with lap",
                    person,
                )
            forearm = items.add(
                "forearm",
                "skin",
                polygon(arm, True),
                "aligned limb",
                person,
                aspect=round(float(len(arm) / width**2), 2),
            )
            items.add("hand", "skin", polygon(hand, True), "distal contact", forearm)
            if band is not None:
                points, metrics = band
                items.add(
                    "wristband",
                    "metal",
                    polygon(points, True),
                    "transverse joint band",
                    forearm,
                    **metrics,
                )
            return


class Pieces:
    def __init__(self, size):
        self.size = size
        self.rows = []

    def add(self, role, form, poly, rule, parent=None, **measurements):
        poly = np.clip(poly, 0, self.size)
        if len(poly) < 3 or cv2.contourArea(poly.astype("f")) < 5:
            return None
        part = {"form": form}
        if role:
            part["role"] = role
            measurements["inferred_role"] = role
        if parent is not None:
            part["parent"] = parent
        self.rows.append(
            (part, poly, {"method": "RGB rules", "rule": rule, **measurements})
        )
        return len(self.rows) - 1


def search_rgb(image):
    """Reduce RGB first, just as in the inventory, to avoid rounding edge changes."""
    ratio = 160 / max(image.shape[:2])
    reduced = cv2.resize(
        image,
        None,
        fx=ratio,
        fy=ratio,
        interpolation=cv2.INTER_AREA if ratio <= 1 else cv2.INTER_LINEAR,
    )
    return reduced


def search_frame(image):
    return cv2.cvtColor(search_rgb(image), cv2.COLOR_RGB2GRAY)


def segment(image, frames, *, baseline=False):
    """The only inputs are RGB and measured quadrilaterals in that RGB frame."""
    size = np.array(image.shape[1::-1])
    if min(size) < 32 or min(size) < 0.15 * max(size):
        return [], {}
    work = np.rint(size * 640 / max(size)).astype(int)
    w, h = work
    scale = work / size
    rgb = cv2.resize(
        image,
        (int(w), int(h)),
        interpolation=cv2.INTER_LINEAR if max(size) < 640 else cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(64 * np.log(rgb.astype("f") + 8), (7, 7), 1.5)
    gradient = np.sqrt(
        sum((cv2.Sobel(smooth, cv2.CV_32F, i, 1 - i) / 8) ** 2 for i in (0, 1)).mean(2)
    )
    occupied = np.zeros_like(gray)
    for q, _ in frames:
        cv2.fillConvexPoly(occupied, np.rint(q * scale).astype("i4"), 1)
    curtains = list(folds(gray))
    for outline, _ in curtains:
        cv2.fillConvexPoly(occupied, np.rint(outline).astype("i4"), 1)
    free = occupied == 0
    items = Pieces(work)
    report = {"frames": len(frames), "fold_counts": [n for q, n in curtains]}
    if frames or curtains:
        walls(gray, gradient, free, items, report, [q * scale for q, _ in frames])
    for outline, n in curtains:
        items.add("curtain", "fabric", outline, "paired vertical folds", fold_count=n)
    plants(rgb, gray, free, items, report)
    for q, support in frames:
        items.add(None, "panel", q * scale, "four supported edges", support=support)
    from .silhouettes import detect

    report["shapes"] = detect(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), items)
    partial_figure(rgb, free, items, report)
    if not baseline:
        from .group_shape import reconsider
        from .object_shapes import layer, search

        native = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        reduced = search_rgb(image)
        small = cv2.cvtColor(reduced, cv2.COLOR_RGB2GRAY)
        peaks = []
        report["objects"] = search(small, items, head_peaks=peaks)
        items.rows = layer(items.rows)
        report["head_context"] = reconsider(small, items, peaks=peaks)
        from . import (
            bezel_shape,
            census_shape,
            cluster_shape,
            contour_heads,
            distant_shape,
            exterior_shape,
            figure_shape,
            flight_shape,
            gait_shape,
            gather_shape,
            hem_shape,
            lineup_shape,
            march_shape,
            motorcar_shape,
            near_shape,
            outline_shape,
            overlap_shape,
            pedestrian_shape,
            plane_shape,
            racket_shape,
            signal_shape,
            span_shape,
            stride_shape,
            tableware_shape,
            terrain_shape,
        )
        from .object_shapes import (
            GATHER_RULE,
            MARCH_RULE,
            OUTLINE_RULE,
            PEDESTRIAN_RULE,
        )

        if peaks:
            report["attached_heads"], report["repeated_figures"] = contour_heads.attach(
                small, items, peaks
            )
        scan = distant_shape.search(native)
        report["distant_people"] = distant_shape.append(
            items, distant_shape.propose(native, scan=scan)
        )
        report["small_silhouettes"] = distant_shape.append(
            items, gather_shape.propose(small), rule=GATHER_RULE
        )
        footprints = pedestrian_shape.peaks_for(small)
        report["pedestrians"] = distant_shape.append(
            items, pedestrian_shape.propose(small, footprints), rule=PEDESTRIAN_RULE
        )
        report["outline_people"] = distant_shape.append(
            items, outline_shape.propose(small, peaks), rule=OUTLINE_RULE
        )
        report["fine_rackets"] = racket_shape.supplement(
            items, racket_shape.finer(image)
        )
        report["fine_signals"] = signal_shape.supplement(
            items, signal_shape.finer(image)
        )
        report["refined_people"] = stride_shape.refine(small, items, scan, peaks=peaks)
        report["extended_people"] = hem_shape.refine(small, items)
        report["standing_outlines"] = distant_shape.append(
            items, march_shape.propose(small, footprints), rule=MARCH_RULE
        )
        report["conflicting_figures"] = overlap_shape.resolve(items)
        observed = terrain_shape.detect(small)
        layers = terrain_shape.insert(items.rows, items.size, observed, trace=True)
        report["outdoor_support"] = layers is not items.rows
        panels = bezel_shape.select(small, bezel_shape.candidates(small))
        items.rows = bezel_shape.insert(layers, items.size, panels, trace=True)
        report["bezel_evidence"] = items.rows is not layers
        foreground = cluster_shape.detect(small, image)
        prior = items.rows
        items.rows = cluster_shape.insert(prior, items.size, foreground, trace=True)
        report["foreground_outlines"] = len(items.rows) - len(prior)
        prior = items.rows
        local = near_shape.detect(small, native, prior, items.size)
        items.rows = near_shape.insert(prior, items.size, local, trace=True)
        report["local_figure_parts"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = lineup_shape.detect(small)
        items.rows = lineup_shape.insert(prior, items.size, observed, trace=True)
        report["cars_and_tables"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = plane_shape.detect(small)
        items.rows = plane_shape.insert(prior, items.size, observed, trace=True)
        report["room_surfaces"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = span_shape.detect(small)
        items.rows = span_shape.insert(prior, items.size, observed, trace=True)
        report["bedding"] = len(items.rows) - len(prior)
        prior = items.rows
        observed, gait_scan = figure_shape.scan(image)
        items.rows = gait_shape.insert(prior, items.size, observed, trace=True)
        report["figures_from_heads"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = motorcar_shape.detect(image, small)
        items.rows = motorcar_shape.insert(prior, items.size, observed, trace=True)
        report["vehicle_parts"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = exterior_shape.detect(reduced, small)
        items.rows = exterior_shape.insert(prior, items.size, observed, trace=True)
        report["exterior_regions"] = len(items.rows) - len(prior)
        prior = items.rows
        observed = tableware_shape.detect(small)
        items.rows = tableware_shape.insert(prior, items.size, observed, trace=True)
        report["tableware"] = len(items.rows) - len(prior)
        prior = items.rows
        fine_peaks = census_shape.scan(image, small.shape)
        observed = census_shape.select(image, small.shape, fine_peaks)
        items.rows = census_shape.insert(prior, items.size, observed, trace=True)
        report["distant_crowns"] = len(items.rows) - len(prior)
        from .shape_search import insert_families

        prior = items.rows
        observed = flight_shape.detect(small, image)
        items.rows = insert_families(prior, items.size, observed, trace=True)
        report["flight_pieces"] = len(items.rows) - len(prior)
        from . import scene_checks

        prior = items.rows
        items.rows = scene_checks.refine(
            prior, items.size, small, image, fine_peaks, trace=True, gait_scan=gait_scan
        )
        if max(image.shape[:2]) > max(small.shape):
            from .panel_retry import retry

            items.rows = retry(items.rows, items.size, reduced, small)
        report["additional_pieces"] = len(items.rows) - len(prior)
    return [(part, q / scale, trace) for part, q, trace in items.rows], report
