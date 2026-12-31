"""Five big-endian 32-bit words. Each holds a box, mass level and shape ID.

Fields go from most to least significant as cx, cy, cz (5 bits each), sx,
sy, sz (3 each), mass (2) and shape (6). Box axes use the canonical [-1,1]
frame, with 32 voxel centers per axis.
"""

import numpy as np

# Integer widths minimize worst relative error on 1..32 occupied cells when
# the smallest and largest widths are represented exactly. Worst case is 24%.
HALF_EXTENTS = np.array([1, 2, 3, 4, 7, 12, 19, 32], dtype=float) / 32
_WIDTHS = np.array([5, 5, 5, 3, 3, 3, 2, 6], dtype=np.int64)
_SHIFT = 32 - np.cumsum(_WIDTHS)
_MAX = (1 << _WIDTHS) - 1


def _codes(value, shape):
    codes = np.asarray(value)
    if (
        codes.shape != shape
        or codes.dtype.kind not in "iu"
        or np.any(codes < 0)
        or np.any(codes > _MAX[: shape[-1]])
    ):
        raise ValueError(f"Expected integer array {shape} within the field ranges")
    return codes.astype(np.int64, copy=False)


def box(xyz):
    """Quantize bounds of nonempty voxel centers, returning six int64 indices.

    Count both boundary cells. Centers on a bin edge round toward the positive
    axis and values outside the canonical extent saturate to the nearest bin.
    """
    points = np.asarray(xyz)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or points.dtype.kind not in "iuf"
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected a nonempty array of finite XYZ voxel centers")
    points = points.astype(float, copy=False)
    lo, hi = points.min(0), points.max(0)
    center = 0.5 * lo + 0.5 * hi
    half = 0.5 * hi - 0.5 * lo + 1 / 32
    c = np.floor((center.clip(-1, 1) + 1) * 16).clip(0, 31)
    # The denominator in relative error is fixed for each axis, so the nearest
    # available extent minimizes relative error. Exact ties take the smaller.
    s = np.abs(half.clip(0, 1)[:, None] - HALF_EXTENTS).argmin(1)
    return np.concatenate((c, s)).astype(np.int64)


def frame(boxcode):
    """Return the decoded center and half-extents as two float XYZ arrays."""
    code = _codes(boxcode, (6,))
    return (code[:3] + 0.5) / 16 - 1, HALF_EXTENTS[code[3:]]


def pack(parts):
    """Pack exactly five records into 20 bytes, with no padding or truncation."""
    codes = _codes(parts, (5, 8))
    words = np.bitwise_or.reduce(codes << _SHIFT, axis=1)
    return words.astype(">u4").tobytes()


def unpack(data):
    """Decode five records into a (5,8) int64 array. All bit patterns are valid."""
    if (
        not isinstance(data, (bytes, bytearray, memoryview))
        or memoryview(data).nbytes != 20
    ):
        raise ValueError("Expected a 20-byte shape program")
    words = np.frombuffer(bytes(data), dtype=">u4").astype(np.int64)
    return (words[:, None] >> _SHIFT) & _MAX
