"""Find editable light coat markings on the visible parts of a rest pose."""

import cv2
import numpy as np

from tabby.program import S, visibility


def light_markings(ref, valid, radius):
    """Alternate local two-tone estimates and assignments, excluding the grass."""
    value = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype("f")
    value = cv2.GaussianBlur(value, (3, 3), 0.55)

    def mean(take):
        weight = take.astype("f")

        def smooth(a):
            return cv2.GaussianBlur(a, (0, 0), radius * S)

        count = smooth(weight)
        return (smooth(weight * value) + 0.01 * value) / (count + 0.01)

    local = mean(valid)
    high = value > local + 6
    for _ in range(4):
        dark = mean(valid & ~high)
        bright = mean(valid & high)
        high = value > np.maximum(33, (dark + bright) / 2)
    return high & valid & (bright - dark > 18)


def contour_bands(p, ref):
    ids = visibility(p)
    s = p["surfaces"]
    valid = np.isin(
        ids, [i for i, o in enumerate(s.values(), 1) if o["parent"] != "field"]
    )
    fine = light_markings(ref, valid, 1.8)
    broad = light_markings(ref, valid, 6)
    inside = cv2.erode(valid.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
    for n, (name, o) in enumerate(list(s.items()), 1):
        if name not in p["striped"]:
            continue
        wide = name in {"barrel", "lower_neck"}
        mask = ((ids == n) & (broad if wide else fine)).astype("u1")
        if name.endswith(("_upper", "_thigh", "_shin")):
            mask &= inside
        if wide:
            # Break narrow bridges between adjacent stripes.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        paths = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        paths = sorted(paths, key=cv2.contourArea, reverse=True)
        o.pop("marks", None)
        o.pop("polarity", None)
        o["grain"][0] = 4
        for j, points in enumerate(paths):
            area = cv2.contourArea(points) / (S * S)
            if area < (4 if wide else 1.65):
                continue
            curve = cv2.approxPolyDP(points, (0.64 if wide else 0.44) * S, True)[
                :, 0, :
            ]
            if len(curve) < 3:
                continue
            label = f"{name}_band_{j + 1:02d}"
            s[label] = {
                "parent": o["parent"],
                "depth": o["depth"] + (j + 1) / 1000,
                "outline": ((curve + 0.5) / S).ravel().tolist(),
                "tilt": area > 9,
                "rounded": area > 75,
                "grain": [5, 1.0, 0, 1.3, int(o["depth"] * 713 + j)],
            }
    return p
