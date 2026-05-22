"""
Array backend switch for Mini-Torch.

By default every layer runs on NumPy (CPU), exactly as before. Set the
environment variable MINITORCH_GPU=1 to run the array math on an NVIDIA GPU
through CuPy instead -- CuPy is a near drop-in replacement for NumPy
(einsum, pad, stride_tricks, random, ... all exist), so the layer code is
unchanged; it simply imports ``xp`` from here instead of ``numpy``.

    from backend import xp as np   # in each compute module

Image loading and plotting stay on the CPU (real NumPy); dcgan.py moves each
mini-batch onto the device with to_device() and pulls samples back with
to_cpu() before saving them.
"""
import os
import numpy as _np

USE_GPU = os.environ.get("MINITORCH_GPU", "0") == "1"
xp = _np

if USE_GPU:
    try:
        import cupy as _cp
        xp = _cp
    except Exception as exc:  # pragma: no cover - depends on local install
        print(f"[backend] MINITORCH_GPU=1 but CuPy unavailable ({exc}); "
              f"falling back to NumPy/CPU.")
        USE_GPU = False
        xp = _np


def is_gpu():
    return USE_GPU


def to_device(array):
    """Move a (NumPy) array onto the active backend's device."""
    return xp.asarray(array)


def to_cpu(array):
    """Return a NumPy array on the host, regardless of backend."""
    if USE_GPU:
        return _cp.asnumpy(array)
    return _np.asarray(array)
