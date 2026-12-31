"""Three-frame Lucas-Kanade observations and a fixed motion extrapolator.

All vectors are (dx, dy) in pixels per frame, indexed by the *present* cell.
Camera is the dominant affine displacement, not an estimate of physical pose.
A moving foreground covering most reliable tracks can dominate the fit.
"""

import cv2
import numpy as np

_AXIS = np.arange(32, dtype=np.float32) * 4 + 1.5
_POINTS = np.stack(np.meshgrid(_AXIS, _AXIS), axis=-1).reshape(-1, 2)
_LK = {
    "winSize": (11, 11),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.01),
    "minEigThreshold": 1e-4,
}


def _backward(later, earlier, at):
    """Trace backwards, then reject missing, occluded or inconsistent matches."""
    back, ok, patch_error = cv2.calcOpticalFlowPyrLK(later, earlier, at, None, **_LK)
    tracked = ok.ravel().astype(bool) & np.isfinite(back).all(axis=1)
    tracked &= ((back >= 0) & (back <= 127)).all(axis=1)
    back[~tracked] = at[~tracked]
    check, status, _ = cv2.calcOpticalFlowPyrLK(earlier, later, back, None, **_LK)
    tracked &= status.ravel().astype(bool) & np.isfinite(check).all(axis=1)
    # Use a finite image-width sentinel where the round trip was unavailable.
    error = np.linalg.norm(check - at, axis=1)
    error[~tracked] = 128
    valid = tracked & (error <= 1.25) & (patch_error.ravel() <= 30)
    return back, error, valid


def _camera(flow, valid):
    """Deterministic affine regression with redescending residual weights."""
    design = np.column_stack(((_POINTS - 63.5) / 64, np.ones(len(flow))))
    x = design[valid]
    d = flow[valid]
    coef = np.zeros((3, 2))
    if len(x) >= 8:
        coef[2] = np.median(d, axis=0)
    # A small textured island does not constrain zoom or rotation.
    if len(x) >= 32 and np.linalg.eigvalsh(np.cov(x[:, :2].T))[0] > 0.04:
        initial = coef.copy()
        for _ in range(6):
            residual = np.linalg.norm(d - x @ coef, axis=1)
            scale = max(0.55, 2.5 * np.median(residual))
            weight = 1 / (1 + (residual / scale) ** 2) ** 2
            xt = x.T * weight
            coef = np.linalg.solve(xt @ x + np.eye(3) * 1e-6, xt @ d)
        if np.linalg.norm(coef[:2]) / 64 > 0.5:
            coef = initial
    camera = design @ coef
    # We estimated p - previous(p). Invert that affine coordinate map to
    # predict next(p) - p under an unchanged camera transform.
    future = camera @ np.linalg.inv(np.eye(2) - coef[:2] / 64)
    return camera.astype(np.float32), future.astype(np.float32)


def observe(frames):
    """Observe three chronological 128x128 RGB byte frames, no future input.

    A recent link is valid for a round trip within 1.25 pixels and mean
    patch error at most 30 gray levels. Error is round-trip distance or 128
    when unavailable. Invalid recent motion falls back to camera. Earlier
    displacement follows the same track and defaults to recent motion when
    either link fails. previous_valid flags complete three-frame tracks.
    """
    frames = np.asarray(frames)
    if frames.shape != (3, 128, 128, 3) or frames.dtype != np.uint8:
        raise ValueError("expected three 128x128 RGB uint8 frames in time order")
    first, middle, current = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    middle_xy, error, valid = _backward(current, middle, _POINTS)
    first_xy, _, earlier = _backward(middle, first, middle_xy)
    previous_valid = valid & earlier
    flow = _POINTS - middle_xy
    camera, future = _camera(flow, valid)
    flow[~valid] = camera[~valid]
    previous = middle_xy - first_xy
    previous[~previous_valid] = flow[~previous_valid]

    # Continue local residual motion. Blend in the neighborhood median to
    # damp jitter and fill isolated holes when the surrounding tracks agree.
    local = (flow - camera).reshape(32, 32, 2)
    typical = cv2.medianBlur(local, 3).reshape(-1, 2)
    local = local.reshape(-1, 2)
    motion = np.where(valid[:, None], 0.8 * local + 0.2 * typical, typical)
    # Extrapolate only modest, consistent changes. A large disagreement
    # between successive links is unreliable evidence for acceleration.
    # Remove the change already predicted by the camera transform.
    change = flow - previous - (future - camera)
    change[~previous_valid] = 0
    stable = np.linalg.norm(change, axis=1) <= 0.5 + 0.25 * np.linalg.norm(flow, axis=1)
    forecast = future + motion + 0.2 * change * stable[:, None]
    return {
        "flow": flow.reshape(32, 32, 2),
        "camera": camera.reshape(32, 32, 2),
        "error": error.reshape(32, 32),
        "previous": previous.reshape(32, 32, 2),
        "valid": valid.reshape(32, 32),
        "previous_valid": previous_valid.reshape(32, 32),
        "forecast": forecast.reshape(32, 32, 2),
    }
