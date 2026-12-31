"""Reference-free fragmentation of sampled geometry and rendered silhouettes."""

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

THRESHOLD = 0.12


def _loose3d(points):
    """Retain sample multiplicity, including duplicate points and isolated nodes."""
    n = len(points)
    if not n:
        return 1.0
    if np.linalg.norm(np.ptp(points, axis=0)) <= THRESHOLD:
        return 0.0
    edges = cKDTree(points).query_pairs(THRESHOLD, output_type="ndarray")
    if not len(edges):
        return (n - 1) / n
    # query_pairs stores each edge once. Treat the resulting graph as undirected.
    graph = csr_matrix((np.ones(len(edges), np.uint8), edges.T), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return 0.0
    return float((n - np.bincount(labels).max()) / n)


def _loose2d(mask):
    n = np.count_nonzero(mask)
    if not n:
        return 1.0
    count, labels = cv2.connectedComponents(mask, connectivity=8, ltype=cv2.CV_16U)
    if count <= 2:
        return 0.0
    largest = np.bincount(labels.ravel())[1:].max()
    return float((n - largest) / n)


def metrics(xyz, masks):
    """Score the frozen decoder without fitting, class information or references.

    A 3D edge joins samples at Euclidean distance <= 0.12 in canonical units.
    Each camera contributes equally to silhouette fragmentation and area.
    An empty cloud or empty view receives maximum looseness to penalize collapse.
    A connected shape can still be wrong, so area is reported separately.
    """
    points = np.asarray(xyz, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N × 3 points")
    if masks.shape != (3, 128, 128):
        raise ValueError("Expected three 128 × 128 silhouette masks")
    frames = np.ascontiguousarray(masks).view(np.uint8)
    return {
        "loose3d": _loose3d(points),
        "loose2d": sum(_loose2d(mask) for mask in frames) / len(frames),
        "area": float(masks.mean()),
    }
