"""Calibrated photo SIFT front end for the CUDA matcher.

Build in fast_sfm with
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_120 -Xcompiler=-fPIC -shared sift_cuda.cu -o libsift_cuda.so

This is a local implementation of the SIFT method of Lowe (2004). A three-
interval Gaussian scale space, 3D DoG extrema with quadratic localization and
edge filtering, smoothed 36-bin dominant orientation selection and 4x4x8
trilinear gradient descriptors are computed on the GPU. Each retained feature
gets its strongest orientation first. Spare slots take secondary peaks above
80 percent of the maximum. RootSIFT normalization is optional.
"""

import ctypes as c
from pathlib import Path

import numpy as np

_lib = c.CDLL(str(Path(__file__).with_name("libsift_cuda.so")))
_kernel = _lib.sift_extract
_kernel.argtypes = [c.c_void_p] + [c.c_int] * 6 + [c.c_float] * 2 + [c.c_void_p] * 2
_kernel.restype = c.c_int


def extract(gray, limit=3072, *, first_octave=0, root=True, contrast=0.018, edge=10.0):
    """Return xy[N,limit,2] and descriptors[N,limit,128] with zero padding.

    Input is a batch of uint8 grayscale images. Coordinates are float32 in
    input pixels with the first center at (0.5, 0.5). Descriptor bytes have
    an L2 norm close to 512. first_octave=-1 upsamples before detection.
    Set root=False for conventional clipped L2 SIFT.
    """
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    if gray.ndim != 3 or first_octave not in (-1, 0) or not 1 <= limit <= 8192:
        raise ValueError("Expected grayscale [N,H,W], limit 1..8192 and first octave -1 or 0")
    n, h, w = gray.shape
    if (
        not 1 <= n <= 65535
        or min(h, w) < 32
        or h * w * (4 if first_octave < 0 else 1) > 40_000_000
        or not 0 < contrast < 1
        or not 0 < edge < 1000
    ):
        raise ValueError("Invalid image size or detector thresholds")
    xy = np.empty((n, limit, 2), np.float32)
    desc = np.empty((n, limit, 128), np.uint8)
    status = _kernel(
        gray.ctypes.data,
        n,
        h,
        w,
        limit,
        first_octave,
        int(root),
        contrast,
        edge,
        xy.ctypes.data,
        desc.ctypes.data,
    )
    if status:
        raise RuntimeError(f"CUDA SIFT error {status}")
    return xy, desc
