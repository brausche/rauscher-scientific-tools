"""Correctness tests. Each test runs on the CPU, and also on the GPU when one is available."""

import os
import subprocess
import sys

import numpy as np
import pytest

import rstools
from rstools import to_cpu


# --- Package / backend --------------------------------------------------------

def test_all_exports_exist():
    missing = [name for name in rstools.__all__ if not hasattr(rstools, name)]
    assert missing == []


def test_star_import():
    namespace = {}
    exec("from rstools import *", namespace)
    assert "robust_savgol" in namespace and "robust_gaussian_filter1d" in namespace


def test_backend_follows_input(xp):
    x = xp.zeros(3)
    assert rstools.get_backend(x) is xp
    assert isinstance(to_cpu(x), np.ndarray)


def test_force_cpu_env_var():
    env = dict(os.environ, RSTOOLS_FORCE_CPU="1")
    out = subprocess.run(
        [sys.executable, "-c", "import rstools; print(rstools.HAS_GPU, rstools.FORCE_CPU)"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["False", "True"]


# --- stats --------------------------------------------------------------------

def test_mad_exact_matches_reference(xp, rng):
    x = rng.normal(size=(50, 200)).astype(np.float32)
    ref = 1.482602218505602 * np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
    got = to_cpu(rstools.mad(xp.asarray(x), axis=1, max_samples=None))
    np.testing.assert_allclose(got, ref, rtol=1e-6)


def test_mad_shapes(xp, rng):
    x = xp.asarray(rng.normal(size=(4, 5, 6)))
    assert rstools.mad(x).shape == ()
    assert rstools.mad(x, keepdims=True).shape == (1, 1, 1)
    assert rstools.mad(x, axis=(0, 2)).shape == (5,)
    assert rstools.mad(x, axis=-1, keepdims=True).shape == (4, 5, 1)


def test_mad_ignore_nan(xp, rng):
    x = rng.normal(size=1000)
    x_nan = x.copy()
    x_nan[::3] = np.nan
    got = float(rstools.mad(xp.asarray(x_nan), ignore_nan=True, max_samples=None))
    ref = float(rstools.mad(x[~np.isnan(x_nan)], max_samples=None))
    assert got == pytest.approx(ref)


def test_rmean_rejects_outliers(xp, rng):
    x = rng.normal(10.0, 1.0, size=10000).astype(np.float32)
    x[:100] = 1e6
    m, s = rstools.rmean(xp.asarray(x), return_std=True)
    assert float(m) == pytest.approx(10.0, abs=0.05)
    assert float(s) == pytest.approx(0.9866, abs=0.03)  # clipped Gaussian sigma at 3 sigma
    assert m.dtype == np.float32


# --- robust filters -------------------------------------------------------------

def test_gaussian_mostly_bad_row(xp):
    # Regression: invalid samples used to be zero-filled before computing the
    # median/MAD, which drove the output to 0 when most samples were bad.
    y = np.full((1, 1000), 100.0, np.float32)
    y[0, :600] = np.nan
    out = to_cpu(rstools.robust_gaussian_filter1d(xp.asarray(y), sigma=5))
    np.testing.assert_allclose(out, 100.0, rtol=1e-6)


def test_gaussian_mostly_masked_row(xp):
    y = np.full((2, 500), 7.0, np.float32)
    mask = np.zeros_like(y, dtype=bool)
    mask[:, :400] = True
    y[mask] = -1e4
    out = to_cpu(rstools.robust_gaussian_filter1d(xp.asarray(y), sigma=3, bad_mask=xp.asarray(mask)))
    np.testing.assert_allclose(out, 7.0, rtol=1e-6)


def test_gaussian_all_bad_row_is_nan(xp):
    y = np.full((2, 100), 1.0, np.float32)
    y[0] = np.nan
    out = to_cpu(rstools.robust_gaussian_filter1d(xp.asarray(y), sigma=3))
    assert np.all(np.isnan(out[0]))
    np.testing.assert_allclose(out[1], 1.0)


def test_gaussian_removes_spike(xp, rng):
    y = rng.normal(0, 1, size=(3, 2000)).astype(np.float32)
    y[:, 1000] = 1e5
    out = to_cpu(rstools.robust_gaussian_filter1d(xp.asarray(y), sigma=4))
    assert np.abs(out).max() < 2.0
    assert out.dtype == np.float32


def test_gaussian_integer_input_and_axis(xp):
    y = np.full((40, 6), 12, np.int16)
    out = to_cpu(rstools.robust_gaussian_filter1d(xp.asarray(y), sigma=2, axis=0))
    assert out.dtype == np.float32 and out.shape == (40, 6)
    np.testing.assert_allclose(out, 12.0)


def test_savgol_integer_input(xp):
    # Regression: integer input used to give all zeros (weights rounded to 0).
    z = (np.arange(40, dtype=np.int16) * 10).reshape(1, 40)
    out = to_cpu(rstools.robust_savgol(xp.asarray(z), window_length=5, polyorder=1))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 5:-5], z[0, 5:-5], atol=1e-3)


def test_savgol_integer_in_place_raises(xp):
    with pytest.raises(ValueError):
        rstools.robust_savgol(xp.zeros((2, 30), dtype=xp.int16), in_place=True)


def test_savgol_removes_spike_3d(xp):
    d = np.zeros((2, 3, 200), np.float32)
    d[:, :, 100] = 1e4
    out = rstools.robust_savgol(xp.asarray(d))
    assert out.shape == d.shape and out.dtype == np.float32
    assert float(abs(to_cpu(out)).max()) < 1e-3


def test_savgol_in_place(xp):
    d = xp.asarray(np.ones((2, 50), np.float32))
    out = rstools.robust_savgol(d, in_place=True)
    assert out is d


# --- detector geometry ----------------------------------------------------------

def test_timeseries_roundtrip(xp, rng):
    cube = xp.asarray(rng.normal(size=(2, 8, 16)).astype(np.float32))
    ts = rstools.to_timeseries(cube, n_out=4)
    assert ts.shape == (2, 4, 8 * 4)
    back = rstools.from_timeseries(ts, ny=8)
    np.testing.assert_array_equal(to_cpu(back), to_cpu(cube))


def test_timeseries_matches_xslice(rng):
    cube = rng.normal(size=(1, 3, 16))
    ts = rstools.to_timeseries(cube, n_out=4)
    for out in range(4):
        expected = cube[0, :, rstools.xslice(out, 4)].ravel()
        np.testing.assert_array_equal(ts[0, out], expected)


def test_xslice():
    assert rstools.xslice(0, 64) == slice(0, 64, 1)
    assert rstools.xslice(1, 64) == slice(127, 63, -1)
    assert rstools.xslice(1, 64, alternating=False) == slice(64, 128, 1)
    cols = np.arange(128)
    assert list(cols[rstools.xslice(1, 64)]) == list(range(127, 63, -1))


def test_rowcor_removes_channel_offsets(xp, rng):
    nz, ny, nx, n_out = 3, 32, 16, 4
    offsets = np.repeat(np.array([1.0, -2.0, 5.0, 10.0]), nx // n_out)
    D = rng.normal(0, 0.01, size=(nz, ny, nx)) + offsets
    out = to_cpu(rstools.rowcor(xp.asarray(D), n_out=n_out))
    assert out.dtype == np.float32
    assert np.abs(out).max() < 0.1


def test_rowcor_validation(xp):
    D = xp.zeros((2, 8, 10))
    with pytest.raises(ValueError):
        rstools.rowcor(D, n_out=4)
    with pytest.warns(DeprecationWarning):
        rstools.rowcor(xp.zeros((2, 8, 8)), nout=4)


def test_stretch_time_axis(xp):
    D = xp.asarray(np.tile(np.linspace(0, 1, 100, dtype=np.float32), (2, 3, 1)))
    out = rstools.stretch_time_axis(D, n_target=250)
    assert out.shape == (2, 3, 250) and out.dtype == np.float32
    np.testing.assert_allclose(to_cpu(out)[..., 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(to_cpu(out)[..., -1], 1.0, atol=1e-6)


def test_legendre_fits_line_on_data_device(xp):
    nz = 11
    L = rstools.Legendre(nz, deg=1, like=xp.zeros(1))
    assert L.backend is xp
    ramp = xp.asarray((3.0 + 2.0 * np.asarray(to_cpu(L.x)))[:, None].astype(np.float32))
    coeffs = to_cpu(L.F @ ramp)
    np.testing.assert_allclose(coeffs[:, 0], [3.0, 2.0], atol=1e-5)
    np.testing.assert_allclose(to_cpu(L.M @ ramp), to_cpu(ramp), atol=1e-5)


def test_legendre_match():
    L = rstools.Legendre(5, use_gpu=False)
    assert L.match(np.zeros(3)).backend is np
