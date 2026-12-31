"""Four-byte orientation for points transformed as X @ R.

Each little-endian word stores the index of the largest absolute quaternion
component in bits 30–31. Its sign is made nonnegative. The remaining components
in SciPy XYZW order occupy bits 0–9, 10–19 and 20–29, respectively. Each uses
signed two's complement in [-511, 511] to cover [-1/sqrt(2), 1/sqrt(2)].
The unused value -512 is invalid. Zero and the identity are exact.
"""

import numpy as np
from scipy.spatial.transform import Rotation

_SCALE = 511 * np.sqrt(2.0)


def _matrix(value):
    matrix = np.asarray(value)
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iuf":
        raise ValueError("Expected one real 3 × 3 rotation matrix")
    matrix = matrix.astype(float, copy=False)
    if (
        not np.isfinite(matrix).all()
        or np.max(np.abs(matrix)) > 1.00001
        or np.max(np.abs(matrix.T @ matrix - np.eye(3))) > 1e-5
        or np.linalg.det(matrix) <= 0
    ):
        raise ValueError("Expected a proper orthonormal rotation")
    return matrix


def pack_rotation(R):
    """Encode a row-vector rotation matrix as one four-byte word."""
    # SciPy acts on column vectors. Transpose only at this interface.
    q = Rotation.from_matrix(_matrix(R).T).as_quat()
    index = int(np.argmax(np.abs(q)))
    if q[index] < 0:
        q = -q
    word = index << 30
    for i, component in enumerate(np.delete(q, index)):
        value = int(np.rint(component * _SCALE))
        word |= (value & 1023) << (10 * i)
    return word.to_bytes(4, "little")


def unpack_rotation(data):
    """Restore a proper row-vector rotation from exactly four bytes."""
    if (
        not isinstance(data, (bytes, bytearray, memoryview))
        or memoryview(data).nbytes != 4
    ):
        raise ValueError("Expected exactly four bytes")
    word = int.from_bytes(data, "little")
    index = word >> 30
    values = np.array([((word >> shift) & 1023) for shift in (0, 10, 20)])
    values[values >= 512] -= 1024
    if np.any(values == -512):
        raise ValueError("Reserved rotation coordinate")
    small = values / _SCALE
    # Even at the smallest magnitude in each rounding bin, the omitted
    # component must be able to be the largest. Allow ties before quantization.
    lower = np.maximum(np.abs(values) - 0.5, 0) / _SCALE
    if lower @ lower + lower.max() ** 2 > 1 + 1e-12:
        raise ValueError("Inconsistent largest quaternion component")
    missing = np.sqrt(1 - small @ small)
    q = np.insert(small, index, missing)
    return Rotation.from_quat(q).as_matrix().T


def angle(R, S):
    """Shortest angular discrepancy in degrees, in [0, 180]."""
    relative = _matrix(R).T @ _matrix(S)
    return float(np.rad2deg(Rotation.from_matrix(relative).magnitude()))
