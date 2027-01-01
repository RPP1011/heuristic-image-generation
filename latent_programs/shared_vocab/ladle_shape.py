"""Find spoons from a rounded head, neck and thin, persistent handle.

Try connected outlines in luminance and color contrast. Saturation can
separate reflective metal (which spans several brightness levels) from
the surface beneath it. All decisions require the shape itself.
"""

import cv2 as cv
import numpy as np


def profiles(g, levels):
    """Align the broad end first. Measure width and midline in 13 slices."""
    f = cv.GaussianBlur(g, (3, 3), 0.6)
    for val in levels:
        f2 = cv.copyMakeBorder(
            cv.threshold(f, val, 255, cv.THRESH_BINARY)[1],
            1,
            1,
            1,
            1,
            cv.BORDER_CONSTANT,
            value=255,
        )
        for c in cv.findContours(
            f2, cv.RETR_LIST, cv.CHAIN_APPROX_NONE, offset=(-1, -1)
        )[0]:
            if not 47 <= len(c) <= 300:
                continue
            (x, y), (a, b), angle = cv.minAreaRect(c)
            if a < b:
                a, b, angle = b, a, angle + 90
            if not (5 <= b <= 40 and 25 <= a <= 130 and 2.15 * b < a < 7 * b):
                continue
            if not 0.27 < cv.contourArea(c) / (a * b) < 0.68 or len(c) > 2.55 * a:
                continue
            t = np.deg2rad(angle)
            u, v = np.cos(t), np.sin(t)
            # Coordinates in the minimum-area box, in length and width units.
            p = c.reshape(-1, 2).astype("f") - [x, y]
            X = (p[:, 0] * u + p[:, 1] * v) / a
            Y = (-p[:, 0] * v + p[:, 1] * u) / b
            n = 13
            k = np.clip(((X + 0.5) * n).astype(int), 0, n - 1)
            top = np.full(n, -1.0)
            bot = np.full(n, 1.0)
            np.maximum.at(top, k, Y)
            np.minimum.at(bot, k, Y)
            if top[0] - bot[0] < top[-1] - bot[-1]:
                top, bot = -bot[::-1], -top[::-1]
                u, v = -u, -v
            w = top - bot
            if np.max(w[1:5]) < 0.82 or np.max(w[8:12]) > 0.51:
                continue
            yield np.array([x, y, a, b, u, v, len(c)]), w, (top + bot) * 0.5


def points(axis, t, z):
    x, y, a, b, u, v, _ = axis
    return np.array([x, y]) + np.array([t, z]).T @ np.array(
        [[a * u, a * v], [-b * v, b * u]]
    )


def candidates(g, levels):
    """Fit either a long-handled or short-handled spoon, ignoring polarity."""
    for axis, w, h in profiles(g, levels):
        _, _, a, b, _, _, n = axis
        if 3.6 < a / b < 4.1:
            continue
        short = a / b < 4.1
        if not short:
            ideal = [0.68, 0.93, 0.97, 0.76]
        else:
            ideal = [0.59, 0.84, 0.98, 0.99, 0.93, 0.73]
        j = len(ideal)
        head = w[:j]
        width = w[j + 1 :]
        # Allow a sloped handle, but penalize any bend along its length.
        err = np.linalg.norm(head - ideal) + np.linalg.norm(
            width - (0.29 if not short else 0.21)
        )
        err += np.linalg.norm(h[:j] - np.mean(h[:j]))
        err += np.linalg.norm(h[j:] - np.linspace(h[j], h[-1], 13 - j)) + 0.65 * abs(
            n / a - (2.05 if not short else 2.18)
        )
        if err > 0.70:
            continue
        t = (np.arange(13) + 0.5) / 13 - 0.5
        # Test that both flanks contrast with the center along the entire object.
        p = np.hstack([h + x for x in (-w * 0.5 - 0.22, 0 * w, w * 0.5 + 0.22)])
        xy = points(axis, np.tile(t, 3), p).reshape(3, 13, 2)
        left, center, right = cv.remap(
            g.astype("f"),
            xy.astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        amp = max(
            (center - np.maximum(left, right), np.minimum(left, right) - center),
            key=np.min,
        )
        values = [err, center.std(), amp[:j].mean(), amp[j + 1 :].mean(), amp.min()]
        yield axis, w, h, short, values


def search(gray, image):
    yield from candidates(gray, range(68, 238, 11))
    if image is not None:
        sm = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
        for channel in cv.split(sm):
            yield from candidates(channel, (110, 145, 180))
        yield from candidates(
            cv.cvtColor(sm, cv.COLOR_RGB2HSV)[:, :, 1], (100, 135, 170)
        )


def outline(axis, w, h, short):
    """Represent both parts with a single editable 11-vertex contour."""
    j = 6 if short else 4
    t = (j + 0.4) / 13
    ts = np.r_[0, 0.13, 0.45, 0.75, 1.0] * t
    z = np.array([0, 0.32, 0.51, 0.44, 0.18])
    center = np.median(h[:j])
    handle = np.median(w[j + 1 :]) * 0.5
    return points(
        axis,
        np.r_[ts, 1, 1, ts[:0:-1]] - 0.5,
        np.r_[center + z, h[-1] + handle, h[-1] - handle, center - z[:0:-1]],
    )


RULE = "ellipse tapering to a narrow continuous handle"


def supported(gray, axis, widths, centers, short):
    """Confirm a closed broad end and a shaft that does not taper to a point."""
    shaft = widths[7 if short else 5 :]
    if (
        shaft[-1] < 0.55 * shaft[0]
        or np.std(shaft - np.linspace(shaft[0], shaft[-1], len(shaft))) > 0.075
    ):
        return False
    # Check longitudinal changes at both ends separately from the side tests.
    # Only the narrow handle can leave the picture.
    g = gray.astype("f")
    for sign, z in [(-1, centers[0]), (1, centers[-1])]:
        t = sign * np.linspace(0.38, 0.64, 14)
        q = points(axis, t, np.full_like(t, z))
        if np.any((q[-1] < 0) | (q[-1] >= g.shape[::-1])):
            if sign < 0:
                return False
            continue
        profile = cv.remap(g, q.astype("f")[:, None, :], None, cv.INTER_LINEAR).ravel()
        if np.ptp(profile) < 40:
            return False
    return True


def detect(gray, image=None):
    if min(gray.shape) < 16:
        return []
    out = []
    seen = []
    for axis, w, h, short, values in sorted(
        search(gray, image), key=lambda r: r[-1][0]
    ):
        err, std, head, stem, weak = values
        if (
            weak < 5
            or min(head, stem) < 30
            or head + stem < 120
            or (not short and std > 18)
        ):
            continue
        if any(np.linalg.norm(a[:2] - axis[:2]) < axis[3] for a in seen):
            continue
        if not supported(gray, axis, w, h, short):
            continue
        seen.append(axis)
        q = np.clip((outline(axis, w, h, short) + 0.5) / gray.shape[::-1], 0, 1)
        details = {
            "method": "longitudinal width profile",
            "width_to_length": round(float(axis[3] / axis[2]), 3),
        }
        out.append((float(2 - err), [("spoon", q)], RULE, details))
    return out
