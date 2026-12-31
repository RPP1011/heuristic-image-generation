"""Small discrete changes to named markings, with smoothness along their paths."""

import cv2
import numpy as np

from .program import S, curve


def follow(gray, path, sign):
    width, *controls = path
    q = curve(controls)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = max(len(controls) // 2, round(d[-1] / 5) + 1)
    t = np.linspace(0, d[-1], n)
    xy = np.stack([np.interp(t, d, col) for col in q.T], 1)
    tangent = np.gradient(xy, axis=0)
    normal = tangent[:, ::-1] * [1, -1]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-7)
    scan = np.arange(-3.5, 3.51, 0.25)

    def read(offset):
        a = xy[:, None] + normal[:, None] * (scan + offset)[None, :, None]
        return cv2.remap(
            gray,
            (S * a - 0.5).astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    def response(radius):
        center = 0.5 * read(0) + 0.25 * (read(-0.6 * radius) + read(0.6 * radius))
        sides = 0.5 * (read(radius * 1.65) + read(-radius * 1.65))
        return sign * (center - sides)

    score = response(width) - 1.8 * scan**2
    links = []
    for i in range(1, len(score)):
        prior = score[i - 1, :, None] - 6 * (scan[:, None] - scan[None, :]) ** 2
        links.append(prior.argmax(0))
        score[i] += prior.max(0)
    j = score[-1].argmax()
    offsets = [scan[j]]
    for link in links[::-1]:
        j = link[j]
        offsets.append(scan[j])
    fitted = xy + np.array(offsets[::-1])[:, None] * normal
    return [width, *np.round(fitted.ravel(), 2).tolist()]


def refine(p, ref):
    gray = cv2.GaussianBlur(
        cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype("f"), (3, 3), 0.9
    )
    for obj in p["surfaces"].values():
        if obj["depth"] < 30:
            continue
        if "grain" in obj:
            obj["grain"][0] = round(
                obj["grain"][0] * (0.55 if obj["depth"] >= 35 else 0.65), 1
            )
        obj["polarity"] = {}
        for key, line in obj.get("marks", {}).items():
            if key.startswith(
                (
                    "stripe",
                    "haunch",
                    "brow",
                    "outer",
                    "toe",
                    "ring",
                    "leg_",
                    "ankle",
                    "wrist",
                )
            ) or key in {
                "fold",
                "shadow",
                "corner",
                "lid",
                "nose_tip",
                "nostril",
                "nose_line_L",
                "nose_line_R",
                "crease",
                "roots1",
                "roots2",
                "roots3",
                "roots4",
                "belly",
            }:
                sign = -1
            elif key.startswith(
                ("glint", "bar", "line", "sheen", "light_", "tuft_")
            ) or key in {
                "lid_light",
                "rim",
                "curl",
                "ridge",
                "paw_rim",
                "crown",
                "right_edge",
                "jaw",
                "cheek_light",
                "blaze",
                "top_light",
            }:
                sign = 1
            else:
                continue
            if key.startswith(("ring", "stripe", "haunch", "leg_", "sheen")):
                line[0] = round(0.81 * line[0], 2)
            obj["polarity"][key] = sign
            obj["marks"][key] = follow(gray, line, sign)
    return p


def glints(obj, ref, xy, y):
    # Recover a few out-of-focus highlights and deeper leaf shadows.
    from .program import design

    i, j = np.floor(xy * S).astype(int).T
    gray = y.mean(1)
    for k in range(14):
        cols = design(obj, xy)
        x = np.stack(list(cols.values()), 1)
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ gray)
        err = np.zeros(ref.shape[:2], np.float32)
        err[j, i] = gray - x @ coef
        score = cv2.GaussianBlur(err, (0, 0), S * 2)
        m = np.argmax(abs(score[j, i]))
        obj["light"]["bokeh_" + str(k)] = [float(v) for v in xy[m]] + [2.5, 2.5]
