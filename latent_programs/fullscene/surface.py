"""Transfer a foreground palette and texture strength across grouping trees.

Donor geometry need not align to the host. Match regions by their relative
brightness and detail strength, leaving the host's pattern identities intact.
"""

import numpy as np

from branches.tree import group, index

_LUMA = np.array([0.299, 0.587, 0.114])


def _coverage(grid, mask):
    h, w = grid.shape[:2]
    m = np.asarray(mask)
    if grid.shape != (h, w, 5) or m.shape != (4 * h, 4 * w):
        raise ValueError("expected a mask at four times the latent grid resolution")
    if not ((m == 0) | (m == 1)).all():
        raise ValueError("expected a binary mask")
    return m.reshape(h, 4, w, 4).mean((1, 3)).ravel()


def _regions(grid, alpha, tree, count):
    """Cut each branch at a scale relative to the visible object area."""
    parents, area = tree
    labels = np.arange(len(area))
    limit = max(1, round(alpha.sum() / count))
    for i in range(len(area) - 2, -1, -1):
        p = parents[i]
        if area[p] <= limit:
            labels[i] = labels[p]
    # Partial cells often contain the original scene. Downweight them when
    # describing the object's palette. Ignore wholly external cells.
    visible = alpha > 0
    _, membership = np.unique(labels[: len(alpha)][visible], return_inverse=True)
    weights = alpha[visible] ** 2
    mass = np.bincount(membership, weights)
    data = grid.reshape(-1, 5)[visible][:, [0, 1, 2, 4]]
    means = np.column_stack(
        [np.bincount(membership, weights * c) / mass for c in data.T]
    )
    # Weighted midranks. Equal brightness gets the same rank in every branch.
    _, bins = np.unique(means[:, :3] @ _LUMA, return_inverse=True)
    amounts = np.bincount(bins, mass)
    ranks = (np.cumsum(amounts) - amounts / 2)[bins] / mass.sum()
    return membership, mass, means, ranks


def _transfer(host, source):
    membership, _, local, rank = host
    _, mass, foreign, percentile = source
    # Smooth the conditional donor palette over nearby ranks and gain levels.
    penalty = ((rank[:, None] - percentile) / 0.12) ** 2
    penalty += ((local[:, 3, None] - foreign[:, 3]) / 3) ** 2
    affinity = np.exp(-0.5 * penalty) * mass
    target = (affinity @ foreign) / affinity.sum(1, keepdims=True)
    return (target - local)[membership]


def _soften(grid, alpha, delta):
    # Soften only the proposed shifts across similar neighbouring cells.
    # Preserve the original luminance edges, pattern IDs and local shading.
    visible = alpha > 0
    field = np.zeros((len(alpha), 4))
    field[visible] = delta
    ids = np.arange(len(alpha)).reshape(grid.shape[:2])
    colors = grid.reshape(-1, 5)[:, :3].astype(float)
    total = field.copy()
    weights = np.ones(len(alpha))
    for axis in (ids, ids.T):
        a, b = axis[:-1].ravel(), axis[1:].ravel()
        similarity = np.exp(-((colors[a] - colors[b]) ** 2).sum(1) / 48)
        for i, j in ((a, b), (b, a)):
            w = similarity * alpha[j]
            total[i] += w[:, None] * field[j]
            weights[i] += w
    return total[visible] / weights[visible, None]


def synthesize(grid, mask, donor, donor_mask, seed, book, params):
    """Return a fresh grid and a compact reproducible description of the edits."""
    alpha = _coverage(grid, mask)
    other = _coverage(donor, donor_mask)
    out = grid.copy()
    trace = {"seed": int(seed), "branches": [], "changed_rgb": 0, "changed_gain": 0}
    if not alpha.any() or not other.any():
        return out, trace
    rng = np.random.default_rng(seed)
    strength = int(rng.integers(46, 73)) / 100
    trace["strength"] = strength
    host_tree = index(group(grid, book, params, "full"))
    donor_tree = index(group(donor, book, params, "full"))
    visible = alpha > 0
    delta = np.zeros((int(visible.sum()), 4))
    scale = int(rng.integers(10, 17))
    trace["scale"] = scale
    for count, weight in ((scale, 0.35), (4 * scale, 0.65)):
        host = _regions(grid, alpha, host_tree, count)
        source = _regions(donor, other, donor_tree, count)
        trace["branches"].append([len(host[1]), len(source[1])])
        delta += weight * _transfer(host, source)

    # Bound shifts of brightness and chroma independently. Keep relative
    # shading within each region and protect already strong edges and stripes.
    delta = _soften(grid, alpha, delta)
    light = (delta[:, :3] @ _LUMA)[:, None]
    tint = 7 * np.tanh((delta[:, :3] - light) / 7)
    shift = strength * (tint + 8 * np.tanh(light / 8))
    cells = grid.reshape(-1, 5)[visible]
    base = cells[:, :3].astype(float)
    room = np.where(shift < 0, base, 31 - base)
    shift *= np.minimum(1, room / 7)
    rgb = base + shift * np.sqrt(alpha[visible, None])
    gain = cells[:, 4]
    change = np.rint(strength * delta[:, 3] * alpha[visible]).clip(-1, 1)
    change[(gain < 2) | (gain >= 10)] = 0
    flat = out.reshape(-1, 5)
    flat[visible, :3] = np.rint(rgb).clip(0, 31)
    flat[visible, 4] = gain + change
    trace["changed_rgb"] = int((flat[visible, :3] != cells[:, :3]).any(1).sum())
    trace["changed_gain"] = int(np.count_nonzero(change))
    return out, trace
