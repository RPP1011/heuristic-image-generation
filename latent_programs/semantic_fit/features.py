"""Classical RGB measurements and compact supervised decision trees."""

import cv2
import numpy as np

N = 128


def features(ref, bounds):
    """Measure contrast, local texture and color on the entire square.

    Exclude only padding and suppress artificial edges at the frame boundary.
    """
    x, y, r, b = np.rint(np.array(bounds) * N / 256).astype(int)
    rgb = cv2.resize(ref, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rgb = cv2.copyMakeBorder(rgb[y:b, x:r], y, N - b, x, N - r, cv2.BORDER_REPLICATE)
    inside = np.zeros((N, N), bool)
    inside[y:b, x:r] = True
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab) / 100
    g = cv2.GaussianBlur(gray, (3, 3), 0.65)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 4
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1) / 4
    grad = np.hypot(dx, dy)
    fields = [*cv2.split(lab), hsv[:, :, 1], grad]
    maps = [grad, gray, hsv[:, :, 1]]
    for radius in (2, 6, 15, 32):

        def mean(arr, side=2 * radius + 1):
            return cv2.blur(arr, (side, side))

        avg = mean(gray)
        var = np.maximum(0, mean(gray**2) - avg**2)
        strength = mean(grad**2)
        coherence = np.hypot(mean(dx**2 - dy**2), mean(2 * dx * dy)) / (
            strength + 0.0001
        )
        delta = np.linalg.norm(mean(lab) - lab, axis=2)
        fields.extend(
            [
                avg,
                gray - avg,
                delta,
                np.sqrt(var),
                coherence,
                mean(grad),
                mean(hsv[:, :, 1]),
            ]
        )
        maps.extend([coherence, np.sqrt(var), delta])
    local = np.stack(fields, axis=2)
    # Position-free color/texture statistics plus broad directional cues.
    summary = []
    for v in [*cv2.split(lab), *maps]:
        z = v[inside]
        summary.extend([z.mean(), z.std(), *np.percentile(z, [10, 50, 90, 98])])
    Y, X = np.mgrid[y:b, x:r]
    radius = np.hypot((Y - y) / (b - y) - 0.5, (X - x) / (r - x) - 0.5)
    for v in [gray, grad, hsv[:, :, 1], maps[4], maps[9]]:
        a = v[inside].reshape(radius.shape)
        summary.extend(
            [
                a[radius < 0.28].mean(),
                a[radius > 0.48].mean(),
                np.std(a.mean(0)),
                np.std(a.mean(1)),
            ]
        )
    angle = np.arctan2(dy[inside], dx[inside]) % np.pi
    hist = np.histogram(angle, 12, (0, np.pi), weights=grad[inside])[0]
    summary.extend(hist / (hist.sum() + 0.001))
    hue = np.histogram(
        hsv[:, :, 0][inside], 12, (0, 360), weights=hsv[:, :, 1][inside]
    )[0]
    summary.extend(hue / (hue.sum() + 0.001))
    return np.asarray(summary, np.float32), local, inside


def train_forest(x, y, weights, trees, leaves):
    """Freeze numeric nodes and leaf distributions. No pickle or input exemplars."""
    from sklearn.ensemble import ExtraTreesClassifier

    model = ExtraTreesClassifier(
        n_estimators=trees,
        max_features=0.42,
        max_leaf_nodes=leaves,
        random_state=347,
        n_jobs=1,
    ).fit(x, y, sample_weight=weights)
    n = 2 * leaves - 1
    table = np.zeros((trees, n, 4 + int(y.max()) + 1), np.float32)
    for row, tree in zip(table, model.estimators_, strict=True):
        t = tree.tree_
        m = t.node_count
        nonleaf = t.children_left >= 0
        row[:m, :4] = np.stack(
            [t.children_left, t.children_right, t.feature, t.threshold], 1
        )
        # Negative feature identifies a leaf. Store self loops for vectorized traversal.
        li = np.where(~nonleaf)[0]
        row[li, :2] = li[:, None]
        row[li, 2] = 0
        values = t.value[:, 0, :]
        row[:m, 4:][:, model.classes_] = values / values.sum(1, keepdims=True)
        row[np.where(nonleaf)[0], 4:] = 0
    return table


def predict(forest, x):
    res = np.zeros((len(x), forest.shape[2] - 4), np.float32)
    ix = np.arange(len(x))
    for nodes in forest:
        left, right, feat = nodes[:, :3].T.astype(int)
        thresh = nodes[:, 3]
        node = np.zeros(len(x), int)
        for _ in range(len(nodes)):
            new = np.where(x[ix, feat[node]] <= thresh[node], left[node], right[node])
            if np.array_equal(new, node):
                break
            node = new
        res += nodes[node, 4:]
    return res / len(forest)
