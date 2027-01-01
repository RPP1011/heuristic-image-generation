"""Measure the extent of a localized cat face, with movable ears and eyes."""

import cv2
import numpy as np

from .animal_body import consensus
from .companion_shape import nearby
from .feline import face, locate_all


def eye_pair(chip):
    """Find supported, similarly sized peaks near the two expected eye sockets."""
    g = cv2.GaussianBlur(chip, (3, 3), 0.8)
    # Dark pupils and catchlights both contribute. Suppress one-dimensional edges.
    small = cv2.GaussianBlur(g, (7, 7), 1.85)
    residual = np.abs(g - small)
    energy = cv2.blur(residual, (6, 5))
    y, x = np.mgrid[37:50, 24:36]
    proximity = np.exp(-((x - 29.5) ** 2 + (y - 43.5) ** 2) / 34)
    left = energy[y, x] * proximity
    right = energy[y, 80 - x] * proximity
    # Require vertical consistency while allowing yaw.
    combined = np.sqrt(left.max(1)[:, None] * right.max(1)[None, :])
    combined *= np.exp(-(np.subtract.outer(y[:, 0], y[:, 0]) ** 2) / 20.0)
    j, k = np.unravel_index(combined.argmax(), combined.shape)
    if combined[j, k] < 3 or min(left[j].max(), right[k].max()) < 1.6:
        return []
    centers = [
        (x[j, left[j].argmax()], y[j, 0]),
        (80 - x[k, right[k].argmax()], y[k, 0]),
    ]
    return [
        np.array([[-4, 0], [-1, -2.5], [2, -2], [4, 0], [1, 2.5], [-2, 2]], float)
        + center
        for center in centers
    ]


def outlines(gray, observation):
    """Convert from local head coordinates back to the unpadded frame."""
    c = observation["center"]
    w, t = observation["size"], observation["angle"]
    chip = face(gray, *c, w, t)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def project(poly):
        xy = (np.asarray(poly) - 40) @ rot.T * (w / 80) + c
        return np.clip(xy, 0, gray.shape[1::-1])

    ears = []
    for j, (_, x, y, a, b, _) in enumerate(observation["ears"]):
        outer = np.array([a, 1]) * 18 / np.sqrt(1 + a * a)
        inner = np.array([b, 1]) * 21 / np.sqrt(1 + b * b)
        pts = np.array([[0, 0], outer, [outer[0] - 5, outer[1] + 4], inner]) + [x, y]
        if j == 0:
            pts[:, 0] = 79 - pts[:, 0]
        ears.append(pts)
    # Trace the cheeks and chin around the socket axis. Guide each ray
    # towards the closest sustained boundary in the plausible interval.
    theta = np.arange(12) * (np.pi / 6)
    rays = np.column_stack([np.cos(theta) * 27, np.sin(theta) * 21])
    origin = np.array([40, 43])
    offsets = np.linspace(0.8, 1.22, 15)
    samples = origin + rays[:, None] * offsets[None, :, None]
    smooth = cv2.GaussianBlur(chip, (7, 7), 1.8)
    values = cv2.remap(smooth, samples.astype("f"), None, cv2.INTER_LINEAR)
    votes = np.abs(values[:, 4:] - values[:, :-4])
    votes = np.minimum(votes, 40) - 90 * abs(offsets[None, 2:-2] - 1)
    radius = offsets[2:-2][votes.argmax(1)]
    head = project(origin + rays * radius[:, None])
    result = [("cat_head", head)]
    # Turning the muzzle moves the eye sockets away from the frontal fit.
    eyes = [] if observation.get("offset_cells") else eye_pair(chip)
    for name, points in (("ear", ears), ("eye", eyes)):
        for item in points:
            q = project(item)
            if cv2.contourArea(q.astype("f")) >= 1:
                result.append((name, q))
    return result


def family(gray, observation, body=None):
    """Keep partial observations as head-only when the torso is unsupported."""
    head, *details = outlines(gray, observation)
    root = [("cat", body)] if body is not None else []
    pieces = [*root, head, *[(name, q, len(root)) for name, q in details]]
    evidence = {
        "face": {
            "center": observation["center"],
            "width": observation["size"],
            "angle_rad": observation["angle"],
            "coarse": observation["coarse"],
            "refined": observation["refined"],
            "flank_support": [q[0] for q in observation["ears"]],
            "votes": dict(
                zip(
                    ("left_ear", "right_ear", "crown", "eyes_and_muzzle", "chin"),
                    observation["votes"],
                    strict=True,
                )
            ),
        }
    }
    if "offset_cells" in observation:
        evidence["face"]["offset_cells"] = observation["offset_cells"]
        evidence["face"]["search"] = "paired peaks with upright body"
    return observation["score"], pieces, evidence


def propose(gray):
    accepted = locate_all(gray)
    companions = list(nearby(gray, accepted))
    for observation in accepted:
        body = consensus(gray, *observation["center"], observation["size"])
        if body is not None and companions:
            cx, cy = observation["center"]
            if any(
                np.ptp(body[:, 0]) > abs(cx - other["center"][0])
                for other, _ in companions
            ):
                compact = consensus(gray, cx, cy, observation["size"], upright=True)
                if compact is not None and np.ptp(compact[:, 0]) < np.ptp(body[:, 0]):
                    score, pieces, trace = family(gray, observation, compact)
                    trace["body_refit"] = "upright support beside another body"
                    yield score, pieces, trace
                    continue
        yield family(gray, observation, body)
    for observation, body in companions:
        yield family(gray, observation, body)
