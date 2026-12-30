"""Shared entry points for the original shape operations."""
import ctypes as ct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / 'surface').exists() else ROOT
sys.path[:0] = [str(REPO / 'surface'), str(REPO / 'shoe_grammar')]


def encode(masks):
    decompose = ct.CDLL(str(ROOT / 'encode.so')).decompose
    decompose.argtypes = [ct.c_void_p] * 3
    decompose.restype = ct.c_int

    def one(mask):
        a = np.ascontiguousarray(mask, dtype=np.uint8)
        dist = np.ascontiguousarray(distance_transform_edt(a))
        codes = np.full((64, 3), -1, np.int32)
        decompose(a.ctypes.data, dist.ctypes.data, codes.ctypes.data)
        return codes.astype(np.int8)

    with ThreadPoolExecutor(4) as pool:
        return np.stack(list(pool.map(one, masks)))


def interval(values):
    rng = np.random.default_rng(74)
    samples = rng.choice(values, (2000, len(values))).mean(1)
    return np.percentile(samples, [2.5, 97.5]).tolist()
