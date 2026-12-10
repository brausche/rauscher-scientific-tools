from ._backend import get_backend
from .robust_filters import robust_gaussian_filter1d
from .stats import mad


def flag_outliers(x, row_len, sigma=10.0, nsigma=5.0, max_samples=10000):
    """
    Flag outliers, and their neighbors, in time-ordered samples with 1/f noise.

    The 1/f noise is removed first by subtracting a robust Gaussian smooth along the
    last (time) axis. Samples whose high-passed value lies more than ``nsigma``
    robust standard deviations from zero are outliers. Each outlier's flag then
    grows by one sample before and after it within its row, and to the same
    position one row above and one row below.

    Parameters
    ----------
    x : ndarray
        Array of shape ``(..., n_rows * row_len)`` holding rows of samples laid end
        to end in time order, e.g. the science or reference samples of one output
        from ``to_timeseries``. NumPy or CuPy; NaN samples are ignored.
    row_len : int
        Number of samples in each row. The last axis must be a multiple of it.
    sigma : float, optional
        Standard deviation of the Gaussian smoothing kernel, in samples. Smaller
        values remove more of the 1/f noise; too small starts to absorb the
        outliers themselves. Default is 10.
    nsigma : float, optional
        Outlier threshold in robust standard deviations of the high-passed data.
        Default is 5.
    max_samples : int or None, optional
        Passed to ``mad`` and ``robust_gaussian_filter1d``. None gives exact
        statistics. Default is 10000.

    Returns
    -------
    flags : ndarray of bool
        True for outliers and their neighbors. Same shape and backend as ``x``.

    Notes
    -----
    1) The robust standard deviation is computed separately for each position on
       the leading axes (e.g. each frame and output), so a noisier output gets its
       own threshold.
    2) Neighbors are taken within a row: a flag at the end of one row does not
       spill onto the start of the next.
    3) Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
       Scientific LLC. Implementation and documentation assisted by AI
       (Claude and Gemini).

    Examples
    --------
    >>> flags = flag_outliers(ts_science, row_len=128)
    >>> ts_science[flags] = np.nan
    """
    xp = get_backend(x)
    x = xp.asarray(x)
    if x.shape[-1] % row_len:
        raise ValueError(
            f"Last axis ({x.shape[-1]}) must be a multiple of row_len ({row_len})."
        )

    # 1. Remove the 1/f noise: subtract a robust running mean along time.
    hp = x - robust_gaussian_filter1d(x, sigma, axis=-1, max_samples=max_samples)

    # 2. Outliers: beyond nsigma robust standard deviations of the high-passed data.
    has_nan = bool(xp.isnan(hp).any())
    σ = mad(hp, axis=-1, keepdims=True, max_samples=max_samples, ignore_nan=has_nan)
    out = xp.abs(hp) > nsigma * σ  # NaN compares False, so NaN samples are not flagged

    # 3. Grow each flag by one sample in time and one row up and down.
    o = out.reshape(*out.shape[:-1], -1, row_len)  # (..., rows, row_len)
    f = o.copy()
    f[..., :, 1:] |= o[..., :, :-1]   # sample after
    f[..., :, :-1] |= o[..., :, 1:]   # sample before
    f[..., 1:, :] |= o[..., :-1, :]   # row below
    f[..., :-1, :] |= o[..., 1:, :]   # row above
    return f.reshape(out.shape)
