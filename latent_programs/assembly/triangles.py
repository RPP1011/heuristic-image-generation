"""Two-sided orthographic mesh rasterization in the frozen assembly cameras.

One ray per pixel center, nearest positive depth, lowest input face index on
exact ties. Color never participates in visibility. Subpixel triangles may
miss all sample centers. No smoothing or support filling is applied.
"""

import numpy as np

from .render import CAMERAS

_SIDE = 128
_BATCH = 131072


def _bounds(coords, faces):
    a, b, c = faces.T
    lo = np.minimum(np.minimum(coords[a], coords[b]), coords[c])
    hi = np.maximum(np.maximum(coords[a], coords[b]), coords[c])
    # Clip before casting so even a triangle wholly outside has width zero.
    start = np.ceil(lo - 1e-9).clip(0, _SIDE).astype(np.int64)
    end = np.floor(hi + 1e-9).clip(-1, _SIDE - 1).astype(np.int64)
    return start, end - start + 1


def _zbuffer(uv, z, faces):
    x, y = uv.T
    x0, width = _bounds(x, faces)
    y0, height = _bounds(y, faces)
    count = width * height
    ids = np.flatnonzero(count)
    depth = np.full(_SIDE**2, np.inf)
    owner = np.full(_SIDE**2, len(faces), np.int64)
    if not len(ids):
        return depth, owner
    # Expand only the integer samples inside each projected bounding box.
    # Bound memory even for meshes with many large, overlapping triangles.
    ends = np.cumsum(count[ids])
    start = 0
    while start < len(ids):
        offset = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, offset + _BATCH, side="right"))
        batch = ids[start:stop]
        n = count[batch]
        face = np.repeat(batch, n)
        local = np.arange(len(face)) - np.repeat(ends[start:stop] - n - offset, n)
        start = stop
        u = x0[face] + local % width[face]
        v = y0[face] + local // width[face]
        a, b, c = faces[face].T
        bx, by = x[b] - x[a], y[b] - y[a]
        cx, cy = x[c] - x[a], y[c] - y[a]
        dx, dy = u - x[a], v - y[a]
        det = bx * cy - by * cx
        good = np.abs(det) > 1e-12
        det[~good] = 1
        s = (dx * cy - dy * cx) / det
        t = (bx * dy - by * dx) / det
        good &= (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        d = z[a] + s * (z[b] - z[a]) + t * (z[c] - z[a])
        good &= d > 0
        pixel = v[good] * _SIDE + u[good]
        d = d[good]
        # A new minimum invalidates the old owner. If multiple faces now
        # have the minimum depth, scatter the smallest original face index.
        owner[pixel[d < depth[pixel]]] = len(faces)
        np.minimum.at(depth, pixel, d)
        visible = d == depth[pixel]
        np.minimum.at(owner, pixel[visible], face[good][visible])
    return depth, owner


def view(vertices, faces, j, selected=None):
    """Return 128² RGB uint8 and Boolean coverage. Selection is per face.

    The visible selected subset is exactly mask & (rgb[..., 0] > rgb[..., 2]).
    Face winding is ignored. Diffuse illumination comes from upper camera left.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite N × 3 coordinates")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ValueError("Expected integer F × 3 triangles indexing vertices")
    if j not in range(len(CAMERAS)):
        raise ValueError("Camera index must be 0, 1 or 2")
    if selected is not None:
        selected = np.asarray(selected)
        if selected.shape != (len(faces),) or selected.dtype != np.bool_:
            raise ValueError("Selection must contain one Boolean per triangle")
    cam = CAMERAS[j]
    depth, owner = _zbuffer(*cam.project(vertices), faces)
    visible = owner < len(faces)
    ids = owner[visible]
    a, b, c = faces[ids].T
    normals = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    normals[normals @ cam.direction < 0] *= -1
    light = cam.direction - cam.image_axes @ [0.55, 0.8]
    diffuse = np.maximum(normals @ (light / np.linalg.norm(light)), 0)
    near = (3 - depth[visible, None]).clip(-2, 2)
    colors = [65, 123, 176] + near * [19, 31, 29]
    if selected is not None:
        tinted = selected[ids]
        colors[tinted] = [221, 98, 43] + near[tinted] * [16, 26, 17]
    rgb = np.full((_SIDE**2, 3), 232, np.uint8)
    rgb[visible] = np.rint(colors * (0.62 + 0.48 * diffuse[:, None])).clip(0, 255)
    return rgb.reshape(_SIDE, _SIDE, 3), visible.reshape(_SIDE, _SIDE)
