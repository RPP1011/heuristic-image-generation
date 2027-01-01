"""Full-frame geometric measurements in 256-unit scene coordinates."""

import cv2
import numpy as np


def gray_frame(ref, bounds):
    x, y, r, b = np.rint(np.array(bounds) * len(ref) / 256).astype(int)
    img = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    return cv2.copyMakeBorder(
        img[y:b, x:r], y, len(img) - b, x, len(img) - r, cv2.BORDER_REPLICATE
    )


def lookup(field, xy):
    p = np.clip((xy * len(field) / 256).astype(int), 0, len(field) - 1)
    return field[p[..., 1], p[..., 0]]


def ellipses(ref, bounds):
    """Fit closed and partially occluded rims. Rank by support around the full edge."""
    gray = gray_frame(ref, bounds)
    size = len(gray)
    scale = size / 256
    gray = cv2.GaussianBlur(gray, (0, 0), 0.64 * scale)
    edges = cv2.Canny(gray, 26, 72, L2gradient=True)
    d = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5) / scale
    contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    options = []
    lt = np.array(bounds[:2])
    wh = np.array(bounds[2:]) - lt
    for contour in contours:
        if len(contour) < 45 * scale:
            continue
        (x, y), (w, h), angle = cv2.fitEllipse(contour)
        a, b = w / (2 * scale), h / (2 * scale)
        c = np.array([x + 0.5, y + 0.5]) / scale
        if a < 13 or b > 118 or a < 0.37 * b or np.any(abs((c - lt) / wh - 0.5) > 0.44):
            continue
        angle = np.deg2rad(angle)
        u = np.array([np.cos(angle), np.sin(angle)]) * a
        v = np.array([-np.sin(angle), np.cos(angle)]) * b
        theta = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        ray = u * np.cos(theta[:, None]) + v * np.sin(theta[:, None])
        if np.any(c + ray < lt - 3) or np.any(c + ray > lt + wh + 3):
            continue
        band = lookup(d, c + ray[None] * np.array([0.88, 1.0, 1.12])[:, None, None])
        hit = np.exp(-0.5 * band**2 / 1.3**2).mean(1)
        prior = np.linalg.norm((c - lt) / wh - 0.5)
        score = hit[1] + 0.24 * max(hit[0], hit[2]) - 0.32 * prior + 0.001 * b
        options.append((float(score), c, np.stack([u, v])))
    return sorted(options, key=lambda o: -o[0])


def surface(scene, name):
    return np.array(scene["surfaces"][name]["outline"], float).reshape(-1, 2)


def setpath(scene, name, p):
    scene["surfaces"][name]["outline"] = p.round(2).ravel().tolist()


def joint(scene, key, p):
    scene["groups"][key]["pivot"] = p.round(2).tolist()


def stick(start, end, width, taper=1.0):
    v = end - start
    n = np.array([-v[1], v[0]]) * (width / 2) / max(0.01, np.linalg.norm(v))
    return np.stack([start + n, end + n * taper, end - n * taper, start - n])


def radial(scene, ref, bounds, log):
    base = np.array(scene["groups"]["dial"]["pivot"])
    candidates = ellipses(ref, bounds)

    def rank(row):
        score, c, axes = row
        return (
            score
            - 0.003 * np.linalg.norm(c - base)
            + 0.004 * np.sqrt(np.linalg.det(axes))
        )

    if not candidates:
        return
    score, c, axes = max(candidates, key=rank)
    if score < 0.53 or np.linalg.norm(axes[0]) < 18:
        return
    # Symmetric square root maps the unit circle into the projected dial.
    # It removes the arbitrary axis choice of a nearly circular fit.
    _, s, v = np.linalg.svd(axes)
    mat = (v.T * s) @ v
    gray = gray_frame(ref, bounds).astype("f")
    theta = np.deg2rad(np.arange(360))
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    direction = unit @ mat

    def ring(r, num=32):
        t = np.linspace(0, 2 * np.pi, num, endpoint=False)
        return c + r * np.column_stack([np.cos(t), np.sin(t)]) @ mat

    def radial_samples(start, end, n):
        return lookup(
            gray, c + direction[:, None] * np.linspace(start, end, n)[None, :, None]
        )

    # Hands occupy a narrow wedge from the center. Subtract an angular
    # neighborhood to suppress field gradients and two-tone dials.
    response = radial_samples(0.12, 0.91, 40)
    a = np.roll(response, 14, axis=0) - response
    b = np.roll(response, -14, axis=0) - response
    contrast = np.minimum(a, b).clip(-25, 125)
    contrast = (contrast + np.roll(contrast, 1, 0) + np.roll(contrast, -1, 0)) / 3
    long = contrast[:, :34].mean(1)
    short = contrast[:, :20].mean(1)
    gap = abs(np.arange(360)[:, None] - np.arange(360)[None, :])
    value = (long[:, None] + short[None, :]) - 180 * (np.minimum(gap, 360 - gap) < 24)
    minute, hour = np.unravel_index(value.argmax(), value.shape)
    log["dial"] = {
        "support": score,
        "center": c.round(2).tolist(),
        "axes": mat.round(2).tolist(),
        "angles_clockwise_from_right": [int(hour), int(minute)],
    }
    for key in ["dial", "clock", "hour", "minute"]:
        joint(scene, key, c)
    setpath(scene, "rim", ring(1.06))
    setpath(scene, "face", ring(0.96))
    for key, angle, length, width in [
        ("hour", hour, 0.54, 3.8),
        ("minute", minute, 0.81, 2.5),
    ]:
        setpath(scene, key, stick(c, c + direction[angle] * length, width))
    setpath(scene, "hub", c + unit[::30] * 2.9)
    for i in range(12):
        ray = direction[(30 * i - 90) % 360]
        setpath(
            scene,
            f"tick_{i}",
            stick(c + 0.76 * ray, c + 0.90 * ray, 2.4 if i % 3 == 0 else 1.7),
        )


def dark_spot(scene, gray, log):
    key = "iris" if "iris" in scene["surfaces"] else "eye"
    path = surface(scene, key)
    center = path.mean(0)
    radius = np.clip(np.ptp(path, axis=0).mean() / 2, 1, 5)
    search = radius * 3
    step = len(gray) / 256
    fine = cv2.GaussianBlur(gray, (0, 0), max(0.45, radius * 0.45 * step))
    coarse = cv2.GaussianBlur(gray, (0, 0), 2 * radius * step)
    shifts = np.mgrid[-12:13, -12:13].reshape(2, -1).T * search / 12
    p = center + shifts
    contrast = lookup(coarse - fine, p)
    merit = contrast - 32 * (shifts**2).sum(1) / search**2
    i = merit.argmax()
    if merit[i] < 12:
        return
    setpath(scene, key, path + shifts[i])
    joint(scene, "eye", p[i])
    log["eye"] = {"shift": shifts[i].round(2).tolist(), "contrast": float(contrast[i])}


def thin_ray(gray, origin, angles, reach, radius, width, drop=13):
    """Score thin features by sustained contrast against both flanks."""
    grid = np.mgrid[-5:6, -5:6].reshape(2, -1).T / 5
    roots = origin + grid * radius
    t = np.deg2rad(angles)
    unit = np.column_stack([np.cos(t), np.sin(t)])
    normal = np.column_stack([-np.sin(t), np.cos(t)])
    p = (
        roots[:, None, None]
        + unit[None, :, None] * np.linspace(0, reach, 40)[None, None, :, None]
    )
    a = lookup(gray, p)
    d = width * normal[None, :, None]
    contrast = np.minimum(lookup(gray, p + d), lookup(gray, p - d)) - a
    merit = np.clip(contrast, -20, 80) - drop
    total = np.cumsum(merit, 2) / 40
    total -= 0.16 * (grid**2).sum(1)[:, None, None] * drop
    total[:, :, :8] = -np.inf
    i, j, k = np.unravel_index(total.argmax(), total.shape)
    return roots[i], p[i, j, k], float(total[i, j, k])


def beak(scene, gray, log):
    root = np.array(scene["groups"]["bill"]["pivot"])
    head = surface(scene, "crown")
    r = np.clip(np.ptp(head, axis=0).mean() * 0.5, 6, 24)
    direction = np.sign(root[0] - head[:, 0].mean())
    angles = np.arange(-38, 57, 2)
    if direction < 0:
        angles = 180 - angles
    p, q, value = thin_ray(gray, root, angles, r * 3.3, r * 0.63, 2.8)
    if value < 4:
        return
    # Prevent an unconnected shaft when the strongest line starts outside the head.
    if np.linalg.norm(p - head.mean(0)) > 1.26 * r:
        return
    joint(scene, "bill", p)
    setpath(scene, "beak", stick(p, q, 3.1, 0.27))
    log["bill"] = {
        "root": p.round(2).tolist(),
        "tip": q.round(2).tolist(),
        "response": value,
    }


def refine(scene, ref, bounds):
    log = {}
    groups = scene["groups"]
    if "dial" in groups:
        radial(scene, ref, bounds, log)
    if "eye" in groups and "bill" in groups:
        gray = gray_frame(ref, bounds).astype("f")
        dark_spot(scene, gray, log)
        beak(scene, gray, log)
        paired_supports(scene, gray, log)
    for k, v in scene["surfaces"].items():
        if v["parent"] not in ("setting", "world"):
            setpath(scene, k, np.clip(surface(scene, k), bounds[:2], bounds[2:]))
    return log


def outline_sites(graph):
    # Inspect boundaries of the complete silhouette and of broad internal
    # surfaces. Thin lines and markers get their own RGB fitting pass.
    n = 96
    canvas = np.zeros((n + 16, n + 16), np.uint8)
    for i, s in enumerate(graph["surfaces"]):
        p = np.rint(np.array(s["outline"]) * n + n / 2 + 8).astype("i4")
        if cv2.contourArea(p) >= n * n * 0.015:
            cv2.fillPoly(canvas, [p], i + 1)
    eroded = cv2.erode(canvas, np.ones((3, 3), np.uint8))
    points = np.argwhere((canvas > 0) & (eroded != canvas))
    ix = np.linspace(0, len(points) - 1, min(190, len(points))).astype(int)
    return (points[ix, ::-1] - 8) / n - 0.5


def anchor(ref, bounds, graph, pose, log):
    """Try to isolate one dominant edge component on relatively smooth backgrounds."""
    gray = gray_frame(ref, bounds)
    img = cv2.resize(gray, (512, 512))
    edges = cv2.Canny(cv2.GaussianBlur(img, (5, 5), 1.3), 57, 120, L2gradient=True)
    mask = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    lt = np.array(bounds[:2])
    wh = np.array(bounds[2:]) - lt
    if np.count_nonzero(mask) > 0.26 * 4 * wh.prod():
        return pose
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    selected = None
    for i in np.argsort(-stats[:, 4]):
        if not i or stats[i, 4] < 1200:
            continue
        rect = stats[i, :4] / 2
        size = rect[2:] - 4
        c = rect[:2] + rect[2:] / 2
        ratios = size / wh / graph["mean_box"][2:]
        if np.any(size / wh > 0.95) or np.any(ratios < 0.45) or np.any(ratios > 1.9):
            continue
        if np.linalg.norm((c - lt) / wh - pose[:2]) < 0.32:
            selected = i
            break
    if selected is None:
        return pose
    border = outline_sites(graph)
    if len(border) == 0:
        return pose
    edge = (
        cv2.distanceTransform(255 - (edges * (labels == selected)), cv2.DIST_L2, 5) / 2
    )
    # The raised end of an asymmetric object is often more distinctive than
    # the horizontal bulk. Give the upper outline equal influence.
    proposals = []
    for sign in (1, -1):
        for scaley in [0.78, 1, 1.12]:
            for shift in [-0.06, 0, 0.06]:
                shape = size * [1, scaley]
                ctr = c + size * [shift, (scaley - 1) / 2]
                sites = ctr + border * shape * [sign, 1]
                dist = lookup(edge, sites)
                agreement = np.average(
                    np.exp(-0.5 * (dist / 3.0) ** 2),
                    weights=1 + 2 * (border[:, 1] < -0.25),
                )
                proposals.append(
                    (
                        agreement - 0.1 * abs(1 - scaley) - 0.2 * abs(shift),
                        np.r_[(ctr - lt) / wh, shape / wh, sign],
                    )
                )
    support, adjusted = max(proposals, key=lambda v: v[0])
    prior_sites = lt + wh * (pose[:2] + border * pose[2:4] * [pose[4], 1])
    prior_score = np.average(
        np.exp(-0.5 * (lookup(edge, prior_sites) / 3.0) ** 2),
        weights=1 + 2 * (border[:, 1] < -0.25),
    )
    log["edge_comparison"] = [round(float(prior_score), 3), round(float(support), 3)]
    if support < 0.5 or support < prior_score + 0.08:
        return pose
    log["component"] = {
        "box_xywh": rect.tolist(),
        "support": float(support),
        "initial": pose.round(4).tolist(),
    }
    return adjusted


def paired_supports(scene, gray, log):
    """Find two separated narrow supports under the body, or leave them out."""
    body = surface(scene, "body")
    low = body.min(0)
    span = np.ptp(body, axis=0)
    if min(span) < 10:
        return
    choices = []
    for fraction in np.arange(0.3, 0.86, 0.12):
        anchor = low + span * [fraction, 0.9]
        p, q, value = thin_ray(
            gray, anchor, np.arange(55, 126, 2), span[1] * 0.9, 7, 2.8
        )
        if value > 8:
            choices.append((value, p, q))
    candidates = []
    for value, p, q in sorted(choices, key=lambda x: -x[0]):
        if all(abs(p[0] - u[0]) > span[0] * 0.1 for u, v in candidates):
            candidates.append((p, q))
    # Both roles have to be observed. Do not emit the average pair on water.
    keys = ["planted_leg", "raised_leg"]
    objects = scene["surfaces"]
    for name in list(objects):
        if objects[name]["parent"] in keys:
            del objects[name]
    for key in keys:
        scene["groups"].pop(key, None)
    log["supports"] = []
    if len(candidates) < 2:
        return
    front = surface(scene, "beak").mean(0)
    pair = sorted(candidates[:2], key=lambda c: abs(c[0][0] - front[0]))
    # The top of each supported ridge limits the vertical extent of the torso.
    limit = np.mean([p[1] for p, q in pair])
    scale = np.clip((limit - low[1]) / span[1], 0.7, 1.0)
    for name in ["body", "wing"]:
        path = surface(scene, name)
        path[:, 1] = low[1] + scale * (path[:, 1] - low[1])
        setpath(scene, name, path)
    for key in ["bird", "wing"]:
        pivot = np.array(scene["groups"][key]["pivot"])
        pivot[1] = low[1] + scale * (pivot[1] - low[1])
        joint(scene, key, pivot)
    order = objects["body"]["depth"]
    for item in objects.values():
        if item["depth"] >= order:
            item["depth"] += 2
    for i, (key, (p, q)) in enumerate(zip(keys, pair, strict=True)):
        start = p - (q - p) * 0.12
        scene["groups"][key] = {"parent": "bird", "shift": [0, 0], "turn_deg": 0}
        joint(scene, key, start)
        objects[key] = {"parent": key, "depth": order + i}
        setpath(scene, key, stick(start, q, 2.25, 0.68))
        log["supports"].append([start.round(2).tolist(), q.round(2).tolist()])
