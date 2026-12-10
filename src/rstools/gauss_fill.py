import math

import numpy as np
import scipy.fft

from ._backend import get_backend


class GaussFill:
    """
    Gaussian fill: replace NaNs with a Gaussian-weighted average of the surrounding
    valid samples.

    Each missing sample is replaced by the average of the valid samples along the
    last axis, weighted by a Gaussian of standard deviation ``window`` centered on
    it (normalized convolution). Valid samples are returned unchanged. This is a
    local weighted average, not an interpolation. The convolutions are done with
    FFTs, on the GPU for CuPy input and on the CPU for NumPy input. Useful as a
    starting guess for iterative Fourier interpolation.

    Parameters
    ----------
    window : float
        Standard deviation of the Gaussian kernel, in samples. Controls the degree of
        smoothing, and how far from valid data a gap can be filled.
    truncate : float, optional
        The kernel extends ``truncate * window`` samples each side. The data are
        padded by this much so that the two ends of the series do not influence
        each other through the FFT's wrap-around. Default is 4.
    min_weight : float, optional
        Samples whose total kernel weight from valid neighbors is below this (for
        example in the middle of a gap much longer than the kernel) are set to
        ``fill_value`` instead. Default is 1e-3.
    fill_value : float, optional
        Value for samples with too little valid data nearby. Default is 0, suitable
        for zero-mean data such as residuals from line fits. Use NaN to leave them
        unfilled.

    Notes
    -----
    1) The kernel's Fourier transform is computed once for each series length and
       device, then reused, so repeated calls on same-sized data are fast.
    2) Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
       Scientific LLC. Implementation and documentation assisted by AI
       (Claude and Gemini).

    Examples
    --------
    >>> gf = GaussFill(window=5)
    >>> filled = gf.fill(D)  # D: (..., n), NaN where samples are missing
    """

    def __init__(self, window, truncate=4.0, min_weight=1e-3, fill_value=0.0):
        if window <= 0:
            raise ValueError(f"window must be positive, got {window}.")
        self.window = float(window)
        self.truncate = float(truncate)
        self.min_weight = float(min_weight)
        self.fill_value = float(fill_value)
        self._kernels = {}  # (backend name, fft length, dtype) -> rfft of the kernel

    def _fft(self, xp):
        """FFT module: CuPy's on the GPU, SciPy's (multithreaded, keeps float32) on the CPU."""
        return scipy.fft if xp is np else xp.fft

    def _kernel_ft(self, xp, n_fft, dtype):
        key = (xp.__name__, n_fft, np.dtype(dtype).str)
        if key not in self._kernels:
            t = np.fft.fftfreq(n_fft) * n_fft            # sample offsets, wrapped
            g = np.exp(-0.5 * (t / self.window) ** 2)
            g[np.abs(t) > self.truncate * self.window] = 0.0
            g /= g.sum()
            g = xp.asarray(g.astype(dtype))
            self._kernels[key] = self._fft(xp).rfft(g)
        return self._kernels[key]

    def fill(self, D):
        """
        Fill the NaNs in ``D``.

        Parameters
        ----------
        D : ndarray
            Data of shape ``(..., n)``, NumPy or CuPy, with NaN where samples are
            missing. Not modified.

        Returns
        -------
        filled : ndarray
            Same shape, dtype and backend as ``D`` (integer input becomes float32).
            Valid samples are unchanged; each NaN is replaced by the Gaussian-weighted
            average of the valid samples around it, or by ``fill_value`` where there
            are too few.
        """
        xp = get_backend(D)
        D = xp.asarray(D)
        if not xp.issubdtype(D.dtype, xp.floating):
            D = D.astype(xp.float32)
        dtype = D.dtype
        fft = self._fft(xp)
        kw = {"workers": -1} if xp is np else {}

        n = D.shape[-1]
        pad = math.ceil(self.truncate * self.window)
        n_fft = scipy.fft.next_fast_len(n + pad)  # zero padding: no wrap-around
        f_g = self._kernel_ft(xp, n_fft, dtype)

        bad = xp.isnan(D)
        w = (~bad).astype(dtype)                  # weights: 1 for valid, 0 for missing
        x = xp.where(bad, xp.zeros((), dtype), D)  # a copy; the caller's array is untouched

        # Numerator and denominator one at a time, freeing the complex intermediates,
        # to keep peak GPU memory down.
        tmp = fft.rfft(x, n=n_fft, axis=-1, **kw)
        del x
        tmp *= f_g
        num = fft.irfft(tmp, n=n_fft, axis=-1, **kw)[..., :n]
        del tmp
        self._free_gpu_memory(xp)

        tmp = fft.rfft(w, n=n_fft, axis=-1, **kw)
        del w
        tmp *= f_g
        den = fft.irfft(tmp, n=n_fft, axis=-1, **kw)[..., :n]
        del tmp
        self._free_gpu_memory(xp)

        enough = den > self.min_weight
        fill = xp.where(enough, num / xp.where(enough, den, xp.ones((), dtype)),
                        xp.asarray(self.fill_value, dtype=dtype))
        return xp.where(bad, fill.astype(dtype, copy=False), D)

    @staticmethod
    def _free_gpu_memory(xp):
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
