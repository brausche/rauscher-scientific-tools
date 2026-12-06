"""
GPU/CPU backend selection for rstools.

Convention used throughout the package: every function runs on whatever
device its input array lives on. CuPy arrays are processed on the GPU and
NumPy arrays on the CPU. Use ``to_gpu`` / ``to_cpu`` to move data.

GPU support is detected once, at import time. Set the environment variable
``RSTOOLS_FORCE_CPU=1`` before importing rstools to disable the GPU even when
one is available (useful for testing and for comparing CPU and GPU results).
"""

import os

import numpy as np
import scipy.ndimage as _cpu_ndimage


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


FORCE_CPU = _env_flag("RSTOOLS_FORCE_CPU")

cp = None
_gpu_ndimage = None
HAS_GPU = False

if not FORCE_CPU:
    try:
        import cupy as _cp

        if _cp.cuda.runtime.getDeviceCount() > 0:
            import cupyx.scipy.ndimage as _cupyx_ndimage

            cp = _cp
            _gpu_ndimage = _cupyx_ndimage
            HAS_GPU = True
    except Exception:
        # CuPy not installed, no CUDA driver, or no visible device.
        pass


def _is_cupy_array(x):
    return type(x).__module__.split(".", 1)[0] == "cupy"


def get_backend(*args):
    """
    Return the array module (``cupy`` or ``numpy``) to use for ``args``.

    Returns cupy if any arg is a CuPy array, or if no args are passed and a GPU
    is available. Otherwise returns numpy.
    """
    if HAS_GPU:
        if not args:
            return cp
        return cp.get_array_module(*args)
    return np


def get_ndimage(*args):
    """
    Return the ``ndimage`` module matching the backend of ``args``:
    ``cupyx.scipy.ndimage`` for GPU arrays, ``scipy.ndimage`` otherwise.
    """
    if HAS_GPU and get_backend(*args) is cp:
        return _gpu_ndimage
    return _cpu_ndimage


def is_gpu_array(x):
    """Return True if ``x`` is a CuPy array."""
    return _is_cupy_array(x)


def to_cpu(x):
    """Always returns a numpy array on CPU."""
    if _is_cupy_array(x):
        return x.get()
    return np.asarray(x)


def to_gpu(x):
    """Always returns a cupy array on GPU (falls back to numpy if no GPU)."""
    return cp.asarray(x) if HAS_GPU else to_cpu(x)


__all__ = [
    "FORCE_CPU",
    "HAS_GPU",
    "get_backend",
    "get_ndimage",
    "is_gpu_array",
    "to_cpu",
    "to_gpu",
]
