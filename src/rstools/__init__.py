"""
rstools: High-performance astronomical detector processing tools.
Developed by Bernard J. Rauscher, Rauscher Scientific LLC.
"""

from ._backend import FORCE_CPU, HAS_GPU, get_backend, get_ndimage, is_gpu_array, to_cpu, to_gpu
from .gaussian_interp import GaussianInterpolation
from .outliers import flag_outliers
from .polynomials import Legendre
from .readout import to_timeseries, from_timeseries
from .robust_filters import robust_gaussian_filter1d, robust_savgol
from .rowcor import rowcor
from .stats import mad, rmean
from .stretch_time_axis import stretch_time_axis
from .xslice import xslice

__version__ = "1.3.0"

__all__ = [
    # Core Algorithms
    "flag_outliers",
    "GaussianInterpolation",
    "from_timeseries",
    "mad",
    "rmean",
    "rowcor",
    "Legendre",
    "robust_gaussian_filter1d",
    "robust_savgol",
    "stretch_time_axis",
    "to_timeseries",
    "xslice",
    # Device / Backend Utilities
    "FORCE_CPU",
    "HAS_GPU",
    "get_backend",
    "get_ndimage",
    "is_gpu_array",
    "to_cpu",
    "to_gpu",
]

