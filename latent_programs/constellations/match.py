"""Let neighboring matches predict where to find each point in a second view."""

import cv2
import numpy as np

from transport.features import GRID, SIDE, STEP, N
from transport.match import DIST2, SHIFT, encode, field, prior, vote

METHODS = [
    "coordinates",
    "direct",
    "smooth",
    "isolated",
    "displaced",
    "upright",
    "full",
]
K = 2 * N - 1
# Hough space over source position and displacement, without wraparound.
INDEX = (
    np.arange(N**2)[:, None] * K * K
    + (SHIFT[:, :, 1].astype(int) + N - 1) * K
    + SHIFT[:, :, 0].astype(int)
    + N
    - 1
)
RADIUS = 6
KERNEL = cv2.getGaussianKernel(2 * RADIUS + 1, 2.5, cv2.CV_32F)
OFFSET = np.roll(np.arange(N * N).reshape(N, N), (N // 2, N // 2), axis=(0, 1)).ravel()
ROWS = np.arange(len(GRID))


def descriptor(image):
    base = encode(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    codes = []
    for size in (4.0, 8.0):
        points = [cv2.KeyPoint(float(x), float(y), size, 0.0) for x, y in GRID]
        _, features = sift.compute(gray, points)
        f = np.sqrt(features / (features.sum(1, keepdims=True) + 1))
        f -= 0.75 * f.mean(0, keepdims=True)
        codes.append(f / np.sqrt(0.1 + (f * f).sum(1, keepdims=True)))
    # Reduce the authority of points with little observed structure.
    variation = gray.reshape(N, STEP, N, STEP).std((1, 3)).reshape(-1, 1).astype("f")
    precision = variation / (variation + 6.0)
    return (
        base,
        np.concatenate(
            [
                base * np.float32(0.73),
                codes[0] * np.float32(0.48),
                codes[1] * np.float32(0.48),
            ],
            axis=1,
        ),
        precision,
    )


def support(mass):
    volume = np.zeros((N * N, K * K), "f")
    volume.ravel()[INDEX] = mass

    # Each candidate can propose displacement to others but never to itself.
    def smooth(field, n, kernel):
        # Keep a single channel. Independent blocks are batched as extra columns.
        a = field.reshape(n, n, -1)
        for _ in range(2):
            a = (
                cv2.filter2D(
                    a.reshape(n, -1), -1, kernel, borderType=cv2.BORDER_CONSTANT
                )
                .reshape(n, n, -1)
                .transpose(1, 0, 2)
            )
        return a.reshape(n * n, -1)

    nearby = smooth(
        volume.T.copy(), K, cv2.getGaussianKernel(7, 1.05, cv2.CV_32F)
    ).T.copy()
    center = KERNEL[RADIUS, 0] ** 2
    vote = (smooth(nearby, N, KERNEL) - center * nearby) / (1 - center)
    return np.maximum(0, vote.ravel()[INDEX])


def evidence(src, dst):
    _, a, wa = src
    _, b, wb = dst
    sim = a @ b.T
    reliability = wa * wb.T
    cost = sim * 17.0 - DIST2 * 0.028
    w = np.exp(cost - cost.max())
    mutual = w / np.sqrt(w.sum(1, keepdims=True) * w.sum(0, keepdims=True) + 1e-25)
    mass = mutual**2 * (0.12 + 0.88 * reliability)
    agreement = support(mass)
    local = (
        sim * (6.0 + 10.0 * wa)
        + 0.24 * np.log(np.maximum(mutual, 1e-8))
        - DIST2 * 0.032
    )
    extra = 1.55 * np.log1p(agreement * 24000)
    # Distinct reliable matches decide the global facing direction.
    strength = (mass * agreement).max(1)
    quality = float(np.sqrt(np.sort(strength)[-52:] + 1e-10).sum())
    return local, extra, quality, agreement


def decode(scores, flipped=False):
    best = scores.argmax(1)
    # Local soft vote around a single mode avoids averaging remote alternatives.
    center = scores[ROWS, best]
    soft = np.exp((scores - center[:, None]) * 1.25 - DIST2[best] * 0.57)
    xy = soft @ GRID / soft.sum(1, keepdims=True)
    if flipped:
        xy[:, 0] = SIDE - 1 - xy[:, 0]
    return field(xy - GRID)


def prediction(left, right, reflected, *, controls):
    upright = evidence(left, right)
    other = evidence(left, reflected)
    mirror = other[2] > 1.08 * upright[2]
    local, extra, _quality, agreement = other if mirror else upright
    score = local + extra
    out = decode(score, mirror)
    if not controls:
        peak = agreement[ROWS, score.argmax(1)]
        confidence = peak / (peak + 0.00018)
        return out, confidence.reshape(N, N), mirror
    previous = left[0] @ right[0].T
    # Break the source location of the votes while keeping their displacement.
    broken = extra[OFFSET[:, None], OFFSET[None, :]]
    return np.stack(
        [
            np.zeros_like(out),
            field(GRID[prior(previous).argmax(1)] - GRID),
            vote(previous),
            decode(local, mirror),
            decode(local + broken, mirror),
            decode(upright[0] + upright[1]),
            out,
        ]
    ), mirror


def hide(image, k):
    out = image.copy()
    x = k * (SIDE // 4)
    other = np.concatenate([image[:, :x], image[:, x + SIDE // 4 :]], axis=1)
    out[:, x : x + SIDE // 4] = np.rint(other.mean((0, 1))).astype("uint8")
    return out
