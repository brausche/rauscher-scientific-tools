from ._backend import get_backend, get_ndimage


def stretch_time_axis(D, n_target: int = 655360, order: int = 1):
    """
    Stretch the fast-scan time axis of an HxRG datacube via spline interpolation.

    Parameters
    ----------
    D : ndarray
        Datacube with shape (nz, n_out, npix_in), e.g. (55, 32, 524288).
    n_target : int, optional
        Target length for the time axis. Default is 655360.
    order : int, optional
        Spline interpolation order. Default is 1 (linear).

    Returns
    -------
    D_stretched : ndarray
        Stretched array with shape (nz, n_out, n_target) in identical dtype and backend.
    Notes
    -----
    Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
    Scientific LLC. Implementation and documentation assisted by AI
    (Claude and Gemini).
    """
    xp = get_backend(D)
    dtype = D.dtype

    nz, n_out, n_orig = D.shape
    zoom_tuple = (1.0, n_target / n_orig)

    ndimage = get_ndimage(D)

    out = xp.empty((nz, n_out, n_target), dtype=dtype)

    for z in range(nz):
        out[z] = ndimage.zoom(
            D[z],
            zoom=zoom_tuple,
            order=order,
            mode="nearest",
        )

    return out