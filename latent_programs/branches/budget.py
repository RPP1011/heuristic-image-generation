"""Exact evaluation of binary targets against an existing grouping tree.

Selecting a node predicts all its descendant cells positive. Relative to an
empty prediction each true cell saves one error and each false cell costs one.
The target is used only for this oracle measurement, never to construct a tree.
"""

from operator import index

import numpy as np


def _intervals(children, n):
    """Return node IDs in postorder and the start of each subtree interval."""
    tree = np.asarray(children)
    if n < 1 or tree.shape != (n - 1, 2) or tree.dtype.kind not in "iu":
        raise ValueError(
            "expected N-1 pairs of integer child IDs for a nonempty N-cell grid"
        )
    parents = np.arange(n, 2 * n - 1)
    if (tree < 0).any() or (tree >= parents[:, None]).any():
        raise ValueError("children must refer to earlier nodes")
    if not (np.bincount(tree.astype(np.intp, copy=False).ravel()) == 1).all():
        raise ValueError("every non-root node must have one parent")

    # Number of nodes, including internal nodes. No recursion, even for a
    # tree in which each successive merge adds just one leaf.
    pairs = tree.tolist()
    width = [1] * n
    for left, right in pairs:
        width.append(width[left] + width[right] + 1)
    stop = [0] * len(width)
    stop[-1] = len(width)
    for t in range(len(pairs) - 1, -1, -1):
        left, right = pairs[t]
        stop[right] = stop[n + t] - 1
        stop[left] = stop[right] - width[right]
    order = np.empty(len(width), dtype=np.intp)
    order[np.asarray(stop) - 1] = np.arange(len(width))
    start = np.arange(1, len(width) + 1) - np.asarray(width)[order]
    return order, start


def _trace(scores, order, start, k):
    """Trace each budget, preferring fewer nodes on a tie."""
    answers = []
    for limit in range(1, k + 1):
        chosen = []
        end = len(order)
        for b in range(min(limit, len(scores) - 1), 0, -1):
            value = scores[b, end]
            if not value:
                break
            if scores[b - 1, end] == value:
                continue
            # The first prefix attaining this value must select its last node.
            pos = scores[b].searchsorted(value) - 1
            chosen.append(int(order[pos]))
            end = start[pos]
        answers.append(chosen[::-1])
    return answers


def optimal_many(children, masks, k=4):
    """Return one list of k solutions per boolean target in a B x H x W batch."""
    masks = np.asarray(masks)
    k = index(k)
    if masks.ndim != 3 or masks.dtype.kind != "b" or k < 0:
        raise ValueError("expected B x H x W boolean masks and a nonnegative budget")
    batch, h, w = masks.shape
    n = h * w
    order, start = _intervals(children, n)
    # Each subtree is a half-open postorder interval. Two such intervals
    # overlap exactly when one of the nodes is an ancestor of the other.
    prefix = np.zeros((batch, len(order) + 1), dtype=np.int32)
    leaves = np.flatnonzero(order < n)
    prefix[:, leaves + 1] = np.where(masks.reshape(batch, n)[:, order[leaves]], 1, -1)
    np.cumsum(prefix, axis=1, out=prefix)
    gain = prefix[:, 1:] - prefix[:, start]

    # For each possible final node, add the best previous solution ending
    # before its subtree. The running maximum handles skipping nodes and
    # retains the empty solution. Each round is linear in batch * N.
    scores = np.zeros((min(k, n) + 1, batch, len(order) + 1), dtype=np.int32)
    for b in range(1, len(scores)):
        scores[b, :, 1:] = gain + scores[b - 1][:, start]
        np.maximum.accumulate(scores[b], axis=1, out=scores[b])
    return [_trace(scores[:, i], order, start, k) for i in range(batch)]


def optimal(children, mask, k=4):
    """For each budget 1..k, minimize cell errors using at most that many nodes.

    Leaves are row-major cells 0..N-1. Row t contains the children of N+t.
    An empty selection is valid. Each solution is a list of Python integers.
    """
    return optimal_many(children, np.asarray(mask)[None], k)[0]
