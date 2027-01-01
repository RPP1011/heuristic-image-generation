"""Resolve neighboring small, banded bottles on a common horizontal support.

A row of three uniformly dark bodies need not be visible. Instead we require
two matching necks which widen independently, two different body interiors,
light between the bodies and two heels meeting the same ledge. This extra
route deliberately abstains on identical unmarked bottles and tilted rows.
"""

import cv2 as cv
import numpy as np

from . import neck_shape


def _pairs(gray):
    """Find two cap starts at similar height separated by several neck widths."""
    g = gray.astype("f")
    out = []
    for r in (2, 3, 4):
        width = 1 if r == 2 else 3
        bar = cv.boxFilter(g, -1, (width, 2 * r), anchor=(width // 2, 0))
        above = cv.boxFilter(g, -1, (width, r), anchor=(width // 2, r - 1))
        side = np.minimum(np.roll(bar, r, axis=1), np.roll(bar, -r, axis=1)) - bar
        top = np.roll(above, 1, axis=0) - bar
        evidence = np.minimum(side, top)
        vote = evidence + 0.25 * np.minimum(side + top, 120)
        sel = (
            (evidence > 13)
            & (top > 23)
            & (vote >= cv.dilate(vote, np.ones((3, 3), "u1")))
        )
        sel[: 2 * r, :] = False
        sel[-5 * r :, :] = False
        sel[:, : 2 * r] = False
        sel[:, -2 * r :] = False
        y, x = np.where(sel)
        if len(x) < 2:
            continue
        # Nearby rows only. Bound memory even for a dense, periodic texture.
        for start in range(0, len(x), 128):
            block = slice(start, start + 128)
            dx = x[None, :] - x[block, None]
            dy = np.abs(y[None, :] - y[block, None])
            i, j = np.where((dx >= 2.1 * r) & (dx <= 4.0 * r) & (dy <= 1))
            if len(i):
                i += start
                out.append(np.column_stack([x[i], x[j], np.minimum(y[i], y[j])]))
    if out:
        return np.unique(np.vstack(out), axis=0).astype("f")
    return np.empty((0, 3), "f")


def _sample(gray, rows):
    """Sample two neighbors together in eighths of the measured pitch."""
    x, r, y = rows.T
    d = r - x
    u = np.arange(-6, 15, dtype="f") / 8
    v = np.arange(-4, 40, dtype="f") / 8
    xx = x[:, None] + u * d[:, None]
    yy = (y - 0.5)[:, None] + v * d[:, None]
    left, top = np.broadcast_arrays(xx[:, None, :], yy[:, :, None])
    return (
        cv.remap(
            gray,
            left.reshape(len(x), -1),
            top.reshape(len(x), -1),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(left.shape)
        .astype("f")
    )


def _inspect(gray, rows):
    im = _sample(gray, rows)
    pair = np.stack([im[:, :, :13], im[:, :, 8:]], 1)
    air = pair[:, :, :3, 2:11].mean((2, 3))
    neck = pair[:, :, 6:8, 5:8].mean((2, 3))
    scale = np.maximum(air - neck, 16)
    rel = (air[:, :, None, None] - pair) / scale[:, :, None, None]
    diff = np.abs(rel[:, 0, 5:8, 3:10] - rel[:, 1, 5:8, 3:10]).mean((1, 2))
    noise = im[:, :3].std((1, 2)) / scale.mean(1)

    # Both flanks at the neck must be visible. Each side pair should
    # then spread away from the center as it descends into the shoulder.
    def sides(strip):
        return np.stack(
            [strip[:, :, :, 2:5].mean((2, 3)), strip[:, :, :, 8:11].mean((2, 3))], 2
        )

    open_neck = rel[:, :, 5:8, 5:8].mean((2, 3))[:, :, None] - sides(rel[:, :, 5:8])
    flare = (sides(rel[:, :, 10:13]) - sides(rel[:, :, 5:7])).mean(2)
    keep = (
        (scale.min(1) > 22)
        & (diff < 0.2)
        & (noise < 0.15)
        & (open_neck.min((1, 2)) > 0.22)
        & (flare.min(1) > 0.16)
    )
    if not keep.any():
        return
    rows = rows[keep]
    im = im[keep]
    pair = pair[keep]
    scale = scale[keep]
    rel = rel[keep]
    air = air[keep]

    # Find where the two profiles terminate on a continuous strip.
    lip = im[:, 17:39, 2:19]
    delta = lip - im[:, 14:36, 2:19]
    quality = np.abs(delta).mean(2) - lip.std(2) * 1.35 + np.abs(delta.mean(2)) * 0.55
    foot = quality.argmax(1) + 17
    n = np.arange(len(foot))
    heel = pair[n, :, foot - 3, 4:9].mean(2)
    shelf = pair[n, :, foot, 4:9].mean(2)
    step = (shelf - heel) / scale
    depth = (air - heel) / scale
    # A visible seam must separate the bodies, including at their feet.
    cores = pair[:, :, :, 5:8].mean(3)
    seam = (im[:, :, 9:12].max(2) - cores.max(1)) / scale.mean(1)[:, None]
    height = np.arange(im.shape[1])
    body = (height >= 11) & (height < foot[:, None] - 1)
    visibility = (seam * body).sum(1) / body.sum(1)
    # The two interiors may differ even when the cap profiles match.
    # Reject pickets, railings and grids with repeated center profiles.
    profiles = rel[:, :, :, 5:8].mean(3)
    distinct = (abs(profiles[:, 0] - profiles[:, 1]) * body).sum(1) / body.sum(1)
    bright = np.where(body[:, None, :], pair[:, :, :, 4:9].mean(3), 0).max(2)
    band = (bright - heel) / scale
    pitch = rows[:, 1] - rows[:, 0]
    length = (foot - 5) * pitch / 8
    # Require an elongated body with enough space below the shoulder
    # to distinguish its markings from texture at the two endpoints.
    use = (
        (length >= 1.75 * pitch)
        & (step.min(1) > 0.22)
        & (depth.min(1) > 0.45)
        & (depth.max(1) < 1.5)
        & (seam[n, foot - 3] > 0.3)
        & (visibility > 0.15)
        & (distinct > 0.32)
        & (band.max(1) > 0.35)
        & (rows[:, 2] + length + 1 < gray.shape[0])
    )
    for j in np.flatnonzero(use):
        x, r, y = rows[j]
        score = float(np.clip((visibility[j] + distinct[j] + step[j].min()) / 3, 0, 1))
        for cx in (x, r):
            yield score, cx + 0.5, y, pitch[j], length[j]


def _parts(x, y, d, length):
    # Estimate a compact outline from spacing and the measured pairs of
    # endpoints. The narrower upper stem remains separately editable.
    levels = np.array([0, 0.43 * d, 0.70 * d, length - 0.10 * d, length])
    radius = np.array([0.16, 0.16, 0.35, 0.35, 0.29]) * d
    left = np.column_stack([x - radius, y + levels])
    right = np.column_stack([x + radius, y + levels])
    return [
        ("bottle", np.vstack([left, right[::-1]])),
        ("bottle_neck", np.vstack([left[:2], right[:2][::-1]])),
    ]


def _additions(gray, rows):
    found = []
    for start in range(0, len(rows), 128):
        found.extend(_inspect(gray, rows[start : start + 128]))
    if not found:
        return
    seen = [parts[1][1] for _, parts in neck_shape.combined(gray)]
    for score, x, y, d, length in sorted(found, reverse=True):
        parts = _parts(x, y, d, length)
        neck = parts[1][1]
        if any(
            np.linalg.norm(neck.mean(0) - other.mean(0))
            < 1.5 * max(np.ptp(neck[:, 0]), np.ptp(other[:, 0]))
            for other in seen
        ):
            continue
        seen.append(neck)
        yield score, parts


def propose(gray):
    """Yield additional (score, [(role, polygon), ...]) in 160-frame pixels."""
    yield from _additions(gray, _pairs(gray))
