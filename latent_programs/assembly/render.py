"""Fixed orthographic views of unlabeled geometry through the still renderer."""

from dataclasses import dataclass

import numpy as np

from stills.surface import render

ANGLES = ((29, 21), (146, -17), (251, 35))
SCALE = 35.0
RADIUS = 1.02


@dataclass(frozen=True)
class Ortho:
    center: np.ndarray
    direction: np.ndarray
    image_axes: np.ndarray

    def project(self, points):
        xy = 63.5 + SCALE * (points @ self.image_axes)
        z = (self.center - points) @ self.direction
        return xy, z


def camera(azimuth, elevation):
    """Y up. At zero azimuth, the camera is on +Z looking toward the origin."""
    a, e = np.deg2rad([azimuth, elevation])
    d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    down = np.cross(right, d)
    return Ortho(3 * d, d, np.column_stack([right, down]))


CAMERAS = tuple(camera(*angles) for angles in ANGLES)


def view(xyz, j, selected=None):
    """Return uint8 RGB and a Boolean support mask. Selection changes only paint."""
    points = np.asarray(xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N × 3 coordinates")
    if j not in range(len(CAMERAS)):
        raise ValueError("Camera index must be 0, 1 or 2")
    cam = CAMERAS[j]
    # Fixed color ramp in world units, independent of each object's depth range.
    near = (points @ cam.direction)[:, None]
    rgb = [65, 123, 176] + near * [19, 31, 29]
    if selected is not None:
        selected = np.asarray(selected)
        if selected.shape != (len(points),) or selected.dtype != np.bool_:
            raise ValueError("Selection must contain one boolean per point")
        rgb[selected] = [221, 98, 43] + near[selected] * [16, 26, 17]
    packed = np.rint(rgb.clip(0, 255) * (31 / 255)).astype(int) @ [1024, 32, 1]
    features = np.zeros((len(points), 3), np.uint8)
    features[:, 0] = packed >> 8
    features[:, 1] = packed & 255
    # All provenance tags, camera distances and support groups are identical.
    encoding = (np.zeros(3), RADIUS, (cam,), features)
    return render(points, encoding, cam, np.zeros(len(points), np.uint8))


def score(reference, prediction):
    """Average silhouette IoU and full-frame RGB MAE across the fixed cameras."""
    overlaps, errors = [], []
    for j in range(len(CAMERAS)):
        target, a = view(reference, j)
        result, b = view(prediction, j)
        overlaps.append((a & b).sum() / max(1, (a | b).sum()))
        errors.append(np.abs(target.astype(np.int16) - result).mean())
    return {"iou": float(np.mean(overlaps)), "rgb": float(np.mean(errors))}
