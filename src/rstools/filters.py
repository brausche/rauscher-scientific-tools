from ._backend import get_backend


def lowpass_cosine(freq, f_cut, width):
    """
    Raised-cosine low-pass filter response.

    The response is 1 below the transition band, 0 above it, and rolls off as half a
    cosine wave in between::

        f = 1                                          |ν| ≤ f_cut − width/2
        f = (1 + cos(π (|ν| − f_cut + width/2) / width)) / 2    in the transition
        f = 0                                          |ν| ≥ f_cut + width/2

    The slope is zero at both edges of the transition, so the response joins the
    passband and stopband smoothly. That keeps the filter's impulse response compact,
    with less ringing in the time domain than a filter with a kink.

    Parameters
    ----------
    freq : ndarray
        Frequencies at which to evaluate the response, e.g. from
        ``numpy.fft.rfftfreq``. NumPy or CuPy; the result is on the same device.
        Negative frequencies are treated by their absolute value.
    f_cut : float
        Center of the transition band, in the same units as ``freq``. The response
        is 0.5 here (in power, 0.25).
    width : float
        Full width of the transition band, in the same units as ``freq``. Zero gives
        a sharp cutoff: 1 below ``f_cut``, 0.5 at it, and 0 above it.

    Returns
    -------
    f : ndarray
        Real response, same shape as ``freq``, float64, on the same device.

    Raises
    ------
    ValueError
        If ``width`` is negative, or if the transition band would extend below zero
        frequency (``f_cut < width / 2``).

    Notes
    -----
    1) Squaring the response gives the power response. A filter whose amplitude
       rolls off as one quadrant of a sine wave has a raised-cosine power response.
    2) Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
       Scientific LLC. Implementation and documentation assisted by AI
       (Claude and Gemini).

    Examples
    --------
    >>> import numpy as np
    >>> freq = np.fft.rfftfreq(1000, d=1e-5)        # 100 kHz pixel rate
    >>> f = lowpass_cosine(freq, f_cut=2000.0, width=500.0)
    >>> f[0], f[-1]
    (np.float64(1.0), np.float64(0.0))
    """
    xp = get_backend(freq)
    if width < 0:
        raise ValueError(f"width must not be negative, got {width}.")
    if f_cut < width / 2:
        raise ValueError(
            f"The transition band (f_cut ± width/2 = {f_cut} ± {width / 2}) must not "
            f"extend below zero frequency."
        )
    nu = xp.abs(xp.asarray(freq, dtype=xp.float64))
    lo, hi = f_cut - width / 2, f_cut + width / 2

    if width == 0:
        f = xp.where(nu < f_cut, 1.0, 0.0)
        return xp.where(nu == f_cut, 0.5, f)

    x = xp.clip((nu - lo) / width, 0.0, 1.0)   # 0 at the start of the band, 1 at its end
    return 0.5 * (1.0 + xp.cos(xp.pi * x))
