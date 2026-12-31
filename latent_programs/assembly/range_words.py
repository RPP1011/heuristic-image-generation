"""Twenty bytes for a multiset of five inclusive 3D boxes with shape IDs.

Input rows are [xmin, ymin, zmin, xmax, ymax, zmax, shape]. Decoding orders
them lexicographically by (xmin, xmax, ymin, ymax, zmin, zmax, shape).
Identical records retain multiplicity but have no separately stored identity.
After editing records, np.argsort(canonical(records))[i] is the decoded
position corresponding to source row i, breaking ties by input order.

The most significant bit of the big-endian word stores mode. The remaining
159 bits store the colexicographic rank of a combination with replacement.
"""

from bisect import bisect_right
from math import comb

import numpy as np

# First interval ID for each lower endpoint, with upper endpoints increasing.
_START = tuple(lo * (65 - lo) // 2 for lo in range(32))
_INTERVALS = 528
_M = _INTERVALS**3 * 64
_COUNT = comb(_M + 4, 5)
_MODE = 1 << 159


def _ids(records):
    r = np.asarray(records)
    if r.shape != (5, 7) or r.dtype.kind not in "iu":
        raise ValueError("Expected five integer records of length seven")
    if (
        np.any(r < 0)
        or np.any(r[:, :6] >= 32)
        or np.any(r[:, 6] >= 64)
        or np.any(r[:, :3] > r[:, 3:6])
    ):
        raise ValueError("Expected ordered endpoints in 0..31 and shape in 0..63")
    r = r.astype(np.int64, copy=False)
    lo = r[:, :3]
    x, y, z = (lo * (65 - lo) // 2 + r[:, 3:6] - lo).T
    return ((x * _INTERVALS + y) * _INTERVALS + z) * 64 + r[:, 6]


def canonical(records):
    """Return the stable input-row permutation into decoded order."""
    return np.argsort(_ids(records), kind="stable")


def pack(records, mode=0):
    """Rank five records without retaining their input order."""
    if not isinstance(mode, (int, np.integer)) or mode not in (0, 1):
        raise ValueError("Expected mode 0 or 1")
    ids = np.sort(_ids(records))
    # Adding each zero-based ordinal makes the IDs strictly increasing.
    rank = sum(comb(int(v) + i, i + 1) for i, v in enumerate(ids))
    return (int(mode) * _MODE + rank).to_bytes(20, "big")


def unpack(data):
    """Return the canonically ordered int64 records and the mode bit."""
    if (
        not isinstance(data, (bytes, bytearray, memoryview))
        or memoryview(data).nbytes != 20
    ):
        raise ValueError("Expected exactly 20 bytes")
    mode, rank = divmod(int.from_bytes(data, "big"), _MODE)
    if rank >= _COUNT:
        raise ValueError("Unused combination rank")
    rows = np.empty((5, 7), dtype=np.int64)
    upper = _M + 4
    for k in range(5, 0, -1):
        # Largest n below the preceding digit satisfying C(n,k) <= rank.
        n = k - 1
        while n + 1 < upper:
            mid = (n + upper) // 2
            if comb(mid, k) <= rank:
                n = mid
            else:
                upper = mid
        rank -= comb(n, k)
        upper = n
        value, shape = divmod(n - (k - 1), 64)
        rows[k - 1, 6] = shape
        for axis in (2, 1, 0):
            value, interval = divmod(value, _INTERVALS)
            lo = bisect_right(_START, interval) - 1
            rows[k - 1, axis] = lo
            rows[k - 1, axis + 3] = lo + interval - _START[lo]
    return rows, mode
