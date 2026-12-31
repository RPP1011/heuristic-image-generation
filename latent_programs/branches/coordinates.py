"""A leaf-count weighted Haar transform on any ordered binary merge tree.

Each merge stores the RGB mean of its left child minus that of its right.
The root mean completes the N coordinates per channel. Float64 coordinates
are rounded and clipped only when decoding to the original five-bit grid.
"""

from copy import copy

import numpy as np


class Coordinates:
    """Leaves are row-major cells. Row t of children creates node N+t."""

    def __init__(self, grid, children):
        grid, children = np.asarray(grid), np.asarray(children)
        if (
            grid.ndim != 3
            or grid.shape[2] != 5
            or grid.dtype != np.uint8
            or not grid.size
        ):
            raise ValueError("expected a nonempty H x W x 5 uint8 codec grid")
        if grid[..., :3].max() > 31 or grid[..., 4].max() > 15:
            raise ValueError("expected five-bit RGB and four-bit gain indices")
        n = grid.shape[0] * grid.shape[1]
        if children.shape != (n - 1, 2) or children.dtype.kind not in "iu":
            raise ValueError("expected N-1 integer pairs of earlier nodes")
        # Exactly 2N-2 edges. Each non-root node must appear once.
        if (children < 0).any() or (children >= np.arange(n, 2 * n - 1)[:, None]).any():
            raise ValueError("children must refer to earlier nodes")
        self.children = children.astype(np.intp)
        if not np.all(np.bincount(self.children.ravel(), minlength=2 * n - 2) == 1):
            raise ValueError("each non-root node must have exactly one parent")

        self.pattern = grid[..., 3].copy()
        self.gain = grid[..., 4].copy()
        self.size = np.ones(2 * n - 1, dtype=np.intp)
        self._parent = np.full(2 * n - 1, -1, dtype=np.intp)
        sums = np.empty((2 * n - 1, 3), dtype=np.float64)
        sums[:n] = grid[..., :3].reshape(n, 3)
        for node, (a, b) in enumerate(self.children, n):
            self._parent[a] = self._parent[b] = node
            self.size[node] = self.size[a] + self.size[b]
            sums[node] = sums[a] + sums[b]
        means = sums / self.size[:, None]
        self.root = means[-1].copy()
        left, right = self.children.T
        self.detail = means[left] - means[right]
        # Only the color coefficients need copying when editing.
        for arr in (self.pattern, self.gain, self.size, self.children, self._parent):
            arr.setflags(write=False)

    def decode(self):
        """Invert the transform top down, including for very deep trees."""
        n = self.pattern.size
        means = np.empty((2 * n - 1, 3))
        means[-1] = self.root
        for t in reversed(range(n - 1)):
            a, b = self.children[t]
            # P = (na*A + nb*B)/(na+nb), D = A-B.
            unit = self.detail[t] / self.size[n + t]
            means[a] = means[n + t] + self.size[b] * unit
            means[b] = means[n + t] - self.size[a] * unit
        out = np.empty((*self.pattern.shape, 5), dtype=np.uint8)
        # Remove floating point noise at half-level ties after silencing.
        rgb = means[:n].reshape(*self.pattern.shape, 3)
        out[..., :3] = np.rint(rgb.round(10)).clip(0, 31)
        out[..., 3], out[..., 4] = self.pattern, self.gain
        return out

    def _edit(self, node):
        if (
            isinstance(node, (bool, np.bool_))
            or not isinstance(node, (int, np.integer))
            or not 0 <= node < len(self.size)
        ):
            raise ValueError("invalid node index")
        result = copy(self)
        result.root = self.root.copy()
        result.detail = self.detail.copy()
        return result

    def shift(self, node, delta):
        """Add an RGB triple to all descendants by editing only ancestors."""
        result = self._edit(node)
        delta = np.asarray(delta, dtype=np.float64)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("expected a finite RGB delta")
        node = int(node)
        mass = self.size[node] * delta
        while (parent := self._parent[node]) != -1:
            t = parent - self.pattern.size
            sign = 1 if self.children[t, 0] == node else -1
            result.detail[t] += sign * mass / self.size[node]
            node = parent
        result.root += mass / self.size[-1]
        return result

    def silence(self, node):
        """Make this subtree constant at its mean, retaining pattern and gain."""
        result = self._edit(node)
        stack = [int(node)]
        while stack:
            t = stack.pop() - self.pattern.size
            if t >= 0:
                result.detail[t] = 0
                stack.extend(self.children[t])
        return result
