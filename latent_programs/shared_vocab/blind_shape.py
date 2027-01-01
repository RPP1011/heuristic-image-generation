"""Bounded bands of parallel louvers and partially overexposed shades."""

import cv2 as cv
import numpy as np

from . import blinds_shape


def _fields(gray, seeds):
    """Bind six-cycle observations in adjoining columns at a common period."""
    if len(seeds) < 12:
        return
    s = seeds[seeds[:, 2] < 0.74 * len(gray)]
    if len(s) < 12:
        return
    p = s[:, 3]
    # For each seed collect nearby members, then verify a shared phase.
    order = np.argsort(p)
    s = s[order]
    p = s[:, 3]
    d = s[:, 1:3]
    mask = (
        (abs(p - p[:, None]) < 0.08 * p[:, None])
        & (abs(d[:, 0, None] - d[:, 0]) < 7 * p[:, None])
        & (abs(d[:, 1, None] - d[:, 1]) < 6 * p[:, None])
    )
    counts = mask.sum(1)
    taken = np.zeros(len(s), bool)
    g = gray.astype("f")
    for k in np.argsort(-counts):
        if counts[k] < 12:
            return
        if taken[k]:
            continue
        local = mask[k]
        taken |= local
        _err, x, y, ds, sign = s[local].T
        if np.ptp(x) < 8:
            continue
        center = x.mean()
        scales = np.median(ds) * np.linspace(0.965, 1.035, 9)
        slopes = np.linspace(-0.22, 0.22, 45)[:, None]
        phase = (y[:, None, None] - (x[:, None, None] - center) * slopes) / scales
        z = (sign[:, None, None] * np.exp(2j * np.pi * phase)).mean(0)
        n, j = np.unravel_index(abs(z).argmax(), z.shape)
        pitch = scales[j]
        slope = slopes[n, 0]
        power = abs(z[n, j])
        if power < 0.8:
            continue
        phi = np.angle(-z[n, j]) / (2 * np.pi)
        u = (y - (x - center) * slope) / pitch
        good = np.abs((u - phi + 0.25 * (1 + sign) + 0.5) % 1 - 0.5) < 0.15
        if good.sum() < 12:
            continue
        lo, hi = np.rint([u[good].min() - phi - 2.5, u[good].max() - phi + 2.5])
        levels = (np.arange(lo, hi + 1) + phi) * pitch
        xx = np.arange(
            max(0, int(x[good].min()) - 5), min(gray.shape[1], int(x[good].max()) + 6)
        )
        yy = levels[:, None] + (xx - center) * slope
        vals = []
        for dt in [-0.5, 0, 0.5]:
            v = blinds_shape.read(g, xx, yy + dt * pitch)
            vals.append(v)
        peak = vals[1]
        amp = peak - 0.5 * (vals[0] + vals[2])
        valid = (yy > 0) & (yy < len(g) - 1) & (amp > 3)
        horiz = np.flatnonzero(valid.mean(0) > 0.55)
        if len(horiz) < 9 or np.ptp(horiz) < 2.8 * pitch:
            continue
        left, right = horiz[0], horiz[-1] + 1
        vert = np.flatnonzero(valid[:, left:right].mean(1) > 0.6)
        if len(vert) < 6:
            continue
        top, bottom = vert[0], vert[-1] + 1
        section = np.s_[top:bottom, left:right]
        ratio = valid[section].mean()
        contrast = np.median(amp[section])
        variation = np.mean(abs(np.diff(peak[section], axis=1))) / max(contrast, 1)
        white = np.median(peak[section])
        if ratio < 0.64 or variation > 0.8:
            continue
        tx = np.array([xx[left], xx[right - 1] + 1, xx[right - 1] + 1, xx[left]])
        Y = (
            levels[[top, top, bottom - 1, bottom - 1]]
            + (tx - center) * slope
            + np.array([-0.5, -0.5, 0.5, 0.5]) * pitch
        )
        q = np.stack([tx, Y], axis=1).clip([0, 0], gray.shape[::-1])
        yield (
            q,
            np.array(
                [
                    good.sum(),
                    power,
                    pitch,
                    slope,
                    len(vert),
                    ratio,
                    contrast,
                    variation,
                    white,
                ]
            ),
        )


def _bright(gray, seeds, q):
    """Locate slats surviving on both sides of a glare patch above a lower rail."""
    x, y = np.ceil(q.min(0)).astype(int)
    r, b = np.floor(q.max(0)).astype(int)
    w, h = r - x, b - y
    if min(w, h) < 28:
        return
    s = seeds[
        (seeds[:, 1] > x)
        & (seeds[:, 1] < r)
        & (seeds[:, 2] > y)
        & (seeds[:, 2] < y + 0.56 * h)
    ]
    if len(s) < 4:
        return
    left = s[s[:, 1] < x + 0.30 * w]
    right = s[s[:, 1] > r - 0.30 * w]
    if min(len(left), len(right)) < 2:
        return
    pitch = np.median(s[:, 3])
    if max(np.max(abs(a[:, 3] - pitch)) for a in [left, right]) > 0.16 * pitch:
        return
    centers = [np.median(a[:, 2]) for a in (left, right)]
    if abs(centers[0] - centers[1]) > 3 * pitch:
        return
    l = max(x, int(left[:, 1].min() - pitch))
    u = min(r, int(right[:, 1].max() + pitch))
    t = max(y, int(np.mean(centers) - 6 * pitch))
    lo = int(max(centers) + pitch * 0.6)
    hi = min(b - 2, int(max(centers) + 4 * pitch))
    if hi <= lo:
        return
    strip = gray[:, l:u].astype("f")
    drops = strip[lo - 2 : hi - 2] - strip[lo + 2 : hi + 2]
    d = lo + (drops > 18).mean(1).argmax() + 1
    if (drops[d - lo - 1] > 18).mean() < 0.76 or d - t < 6 * pitch:
        return
    interior = strip[t:d]
    if np.mean(interior > 193) < 0.69:
        return
    # Vertical narrow depressions cross the visible stripes as cords.
    ribs = (np.minimum(interior[:, :-4], interior[:, 4:]) - interior[:, 2:-2] > 6).mean(
        0
    )
    columns = np.flatnonzero(ribs > 0.34)
    if len(columns) < 2 or np.ptp(columns) < 0.36 * (u - l):
        return
    return _rect(l, t, u, d), pitch


def _rect(l, t, r, b):
    return np.array([[l, t], [r, t], [r, b], [l, b]], float)


def _inside(q, parent):
    p = cv.convexHull(parent.astype("f"))
    a = cv.convexHull(q.astype("f"))
    return cv.intersectConvexConvex(p, a)[0] / max(cv.contourArea(a), 1)


def _bounds(quads):
    points = np.concatenate(quads)
    return _rect(*points.min(0), *points.max(0))


def _unit(role, q, rule, pitch, size, trace, parent=None):
    form = "clay" if role == "window_blinds" else "paper"
    attr = {"role": role, "form": form}
    if parent is not None:
        attr["parent"] = parent
    detail = {
        "method": "RGB rules",
        "inferred_role": role,
        "rule": rule,
        "uncertain": True,
        "pitch": float(pitch),
    }
    return attr, q * size, detail if trace else rule


def _insert(rows, pos, added):
    if len(rows) + len(added) > 96:
        return rows
    out = [
        (
            {**a, "parent": a["parent"] + len(added)}
            if a.get("parent", -1) >= pos
            else a,
            q,
            t,
        )
        for a, q, t in rows
    ]
    return out[:pos] + added + out[pos:]


def refine(rows, size, gray, rgb, *, trace=False):
    """Recover blinds from independent periodic fields and existing openings."""
    if min(gray.shape) < 50 or len(rows) > 96:
        return rows
    roles = [a.get("role") for a, q, t in rows]
    if set(roles) & {
        "ground",
        "sky",
        "road",
        "water",
        "bus",
        "train",
        "truck",
        "car",
        "boat",
        "airplane",
    }:
        return rows
    windows = [j for j, r in enumerate(roles) if r == "window"]
    slats = [
        j
        for j, r in enumerate(roles)
        if r == "horizontal_slats" and "parent" not in rows[j][0]
    ]
    blinds = [j for j, r in enumerate(roles) if r == "window_blinds"]
    if (
        not windows
        and not slats
        and not set(roles)
        & {"wall", "ceiling", "floor", "back_wall", "bed", "person", "plate"}
    ):
        return rows
    dims = np.asarray(gray.shape[::-1])
    scale = size / dims
    polys = [np.asarray(q).reshape(-1, 2) / scale for a, q, t in rows]
    if blinds:
        return rows
    seeds = np.asarray(blinds_shape.seeds(gray))
    if not 4 <= len(seeds) <= 1250:
        return rows
    if len(slats) >= 3:
        # A series of distinct slatted leaves can have a shared header
        # even when no glass remains visible between them.
        leaves = [polys[j] for j in slats]
        pitches = []
        for q in leaves:
            x, y = q.min(0)
            r, b = q.max(0)
            part = seeds[
                (seeds[:, 1] > x)
                & (seeds[:, 1] < r)
                & (seeds[:, 2] > y)
                & (seeds[:, 2] < b)
            ]
            if len(part) < 18 or np.std(part[:, 3]) > 0.12 * np.mean(part[:, 3]):
                return rows
            # Require support throughout the panel, not a single row repeated across columns.
            if len(np.unique(np.rint(part[:, 2]))) < 0.45 * (b - y) / np.median(
                part[:, 3]
            ):
                return rows
            pitches.append(np.median(part[:, 3]))
        if np.ptp(pitches) > 0.12 * np.mean(pitches) or np.ptp(
            [q[:, 1].min() for q in leaves]
        ) > 2 * np.mean(pitches):
            return rows
        pos = min(slats)
        rule = "aligned louvered leaves sharing a pitch"
        new = _unit(
            "window_blinds", _bounds(leaves), rule, np.mean(pitches), scale, trace
        )
        out = _insert(rows, pos, [new])
        if out is rows:
            return rows
        for j in slats:
            a, q, t = out[j + 1]
            out[j + 1] = ({**a, "parent": pos}, q, t)
        return out
    if slats:
        return rows
    pos = max(
        [
            j + 1
            for j, r in enumerate(roles)
            if r
            in {
                "wall",
                "floor",
                "ceiling",
                "back_wall",
                "window",
                "window_pane",
                "window_mullion",
            }
        ],
        default=0,
    )
    for j in windows:
        result = _bright(gray, seeds, polys[j])
        if result:
            q, pitch = result
            rule = "matching edge-strip periods across glare with a common bottom rail"
            return _insert(
                rows, pos, [_unit("window_blinds", q, rule, pitch, scale, trace, j)]
            )
    if len(seeds) < 24:
        return rows
    fields = []
    for q, v in _fields(gray, seeds):
        n, phase, pitch, _slope, count, support, contrast, variation, white = v
        if n < 25 or phase < 0.8 or q[:, 1].min() > 0.32 * len(gray) or white < 100:
            continue
        in_window = any(_inside(q, polys[j]) > 0.89 for j in windows)
        if in_window:
            if n < 42 or count < 8 or support < 0.76 or variation > 0.64:
                continue
        elif not (
            n >= 58
            and support > 0.78
            and count >= 10
            and variation < 0.40
            and contrast > 7
            and white > 103
        ):
            continue
        # Reject a foreground object disrupting the apparent slat field.
        if not in_window:
            l, t = q.min(0).astype(int)
            r, d = q.max(0).astype(int)
            # At least one vertical endpoint must break the repeating
            # profile. This rejects unbounded horizontal striped surfaces.
            support_edge = False
            for edge, sign in ((l, -1), (r - 1, 1)):
                if not 5 <= edge < dims[0] - 5:
                    continue
                diff = abs(
                    gray[t:d, edge - 3 * sign].astype(float)
                    - gray[t:d, edge + 4 * sign]
                )
                if (diff > max(4, 0.35 * contrast)).mean() > 0.36:
                    support_edge = True
            if not support_edge:
                continue
            patch = rgb[t:d, l:r].astype("f")
            chroma = patch - patch.mean(2, keepdims=True)
            if (abs(chroma - chroma.mean((0, 1))) > 12).mean() > 0.12:
                continue
        fields.append((n, q, pitch))
    if not fields:
        return rows
    accepted = []
    for _, q, pitch in sorted(fields, key=lambda v: -v[0]):
        if any(max(_inside(q, z), _inside(z, q)) > 0.25 for z, p in accepted):
            continue
        accepted.append((q, pitch))
    for j in windows:
        if len(accepted) >= 2 and all(_inside(q, polys[j]) > 0.89 for q, p in accepted):
            rule = "repeating louver fields across a glazed opening"
            added = [
                _unit(
                    "window_blinds",
                    _bounds([q for q, p in accepted]),
                    rule,
                    np.median([p for q, p in accepted]),
                    scale,
                    trace,
                    j,
                )
            ]
            added.extend(
                _unit("horizontal_slats", q, rule, p, scale, trace, pos)
                for q, p in accepted
            )
            return _insert(rows, pos, added)
    rule = "sustained narrow periodic ridges with low along-rail texture"
    return _insert(
        rows,
        pos,
        [_unit("horizontal_slats", q, rule, p, scale, trace) for q, p in accepted],
    )
