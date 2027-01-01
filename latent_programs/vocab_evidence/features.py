"""Small CPU descriptors on the full RGB frame. No fitted masks or proposal crops."""

import cv2
import numpy as np


def content_box(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected a nonempty H × W × 3 RGB8 image")
    if image.shape[0] == image.shape[1]:
        # Legacy exports have symmetric, constant letterboxing. A grayscale
        # conversion changes the padding too. Only recognize the gray version
        # on monochrome inputs with matching bars on two opposite sides.
        padding = np.array([241, 237, 222], dtype=np.uint8)
        monochrome = np.all(image == image[:, :, :1])
        if monochrome:
            padding = cv2.cvtColor(padding[None, None], cv2.COLOR_RGB2GRAY).item()
        y, x = np.where(np.any(image != padding, axis=-1))
        if len(y):
            left, t, r, b = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
            if not monochrome:
                return [left, t, r, b]
            h, w = image.shape[:2]
            if (left == 0 and r == w and t > 0 and b < h and abs(t - (h - b)) <= 1) or (
                t == 0 and b == h and left > 0 and r < w and abs(left - (w - r)) <= 1
            ):
                return [left, t, r, b]
    return [0, 0, image.shape[1], image.shape[0]]


def unpad(image):
    x, y, r, b = content_box(image)
    return image[y:b, x:r]


def describe(image):
    x = unpad(image)
    x = cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    left, top = np.mgrid[8:108:8, 8:108:8]
    points = [
        cv2.KeyPoint(float(u), float(v), s, 0.0)
        for s in [3.0, 6.0]
        for u, v in zip(left.ravel(), top.ravel())
    ]
    _, desc = cv2.SIFT_create().compute(y, points)
    local = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1))
    # Spatial pools preserve coarse layout. Gradient moments and texture
    # statistics help separate visually close object categories.
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2Lab)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    gray = y.astype("f")
    channels = [*cv2.split(lab), hsv[:, :, 1]]
    orient = []
    for sigma in [0.85, 2.5]:
        b = cv2.GaussianBlur(gray, (0, 0), sigma)
        dx = cv2.Sobel(b, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(b, cv2.CV_32F, 0, 1)
        m, a = cv2.cartToPolar(dx, dy)
        a = np.rint(a * 8 / np.pi).astype(int) % 8
        orient.append((a, m))
        channels.append(m)
        u = cv2.blur(dx * dx - dy * dy, (9, 9))
        v = cv2.blur(2 * dx * dy, (9, 9))
        channels.append(cv2.magnitude(u, v) / (cv2.blur(m * m, (9, 9)) + 1))
    lbp = sum(
        ((np.roll(gray, (a, b), (0, 1)) > gray + 3).astype(np.uint8) << j)
        for j, (a, b) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)])
    )
    rows = []
    for lo, hi in [(0, 112), (0, 42), (70, 112), (28, 84)]:
        region = (slice(lo, hi), slice(lo, hi) if lo == 28 else slice(None))
        for c in channels:
            v = c[region]
            rows.extend([v.mean(), v.std(), v.mean(0).std(), v.mean(1).std()])
        for a, m in orient:
            hist = np.bincount(a[region].ravel(), weights=m[region].ravel(), minlength=8)
            rows.extend(np.sqrt(hist / (hist.sum() + 1)))
        hist = np.bincount(
            (hsv[region][:, :, 0] // 10).ravel(), weights=hsv[region][:, :, 1].ravel(), minlength=18
        )
        rows.extend(np.sqrt(hist / (hist.sum() + 1)))
        hist = np.bincount(lbp[region].ravel(), minlength=256)
        rows.extend(np.sqrt(hist / hist.sum()))
    return np.array(rows, dtype="f"), local


if __name__ == "__main__":
    from .source import CACHE, FRAMES

    cv2.setNumThreads(1)
    files = sorted(FRAMES.glob("*-frame.rgb.png"))
    ids = np.array([int(p.name.split("-")[0]) for p in files])
    pairs = [describe(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for p in files]
    global_, local = map(np.stack, zip(*pairs))
    print(global_.shape, local.shape, flush=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE / "features.npz", ids=ids, global_=global_, local=local)
