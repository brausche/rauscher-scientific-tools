"""CPU vs GPU agreement. Skipped automatically when no CUDA GPU is available."""

import numpy as np
import pytest

import rstools
from rstools import to_cpu, to_gpu

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def _both(func, x, *args, **kwargs):
    cpu = func(x, *args, **kwargs)
    gpu = func(to_gpu(x), *args, **kwargs)
    assert rstools.is_gpu_array(gpu) or isinstance(gpu, tuple)
    return cpu, gpu


@pytest.fixture
def cube():
    rng = np.random.default_rng(7)
    d = rng.normal(100.0, 5.0, size=(4, 64, 64)).astype(np.float32)
    d[:, 10, 10] = 1e5  # outlier
    return d


def test_mad_parity(cube):
    # max_samples=None: NumPy and CuPy random generators differ, so subsampled results do too.
    cpu, gpu = _both(rstools.mad, cube, axis=-1, max_samples=None)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-5)


def test_rmean_parity(cube):
    cpu, gpu = _both(rstools.rmean, cube, axis=(1, 2), max_samples=None)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-5)


def test_robust_gaussian_parity(cube):
    cpu, gpu = _both(rstools.robust_gaussian_filter1d, cube, 3.0, max_samples=None)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-4, atol=1e-3)


def test_robust_savgol_parity(cube):
    cpu, gpu = _both(rstools.robust_savgol, cube)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-4, atol=1e-3)


def test_rowcor_parity(cube):
    cpu, gpu = _both(rstools.rowcor, cube, n_out=4)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-4, atol=1e-3)


def test_stretch_parity(cube):
    ts = rstools.to_timeseries(cube, n_out=4)
    cpu, gpu = _both(rstools.stretch_time_axis, ts, n_target=1300)
    np.testing.assert_allclose(to_cpu(gpu), cpu, rtol=1e-5, atol=1e-3)


def test_flag_outliers_parity():
    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.normal(size=(2, 4, 64 * 128)), axis=-1) * 0.3
         + rng.normal(size=(2, 4, 64 * 128))).astype(np.float32)
    x[0, 1, 1000] += 40
    cpu = rstools.flag_outliers(x, 128, max_samples=None)
    gpu = rstools.flag_outliers(to_gpu(x), 128, max_samples=None)
    np.testing.assert_array_equal(to_cpu(gpu), cpu)


def test_gauss_fill_parity():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 4, 3000)).astype(np.float32)
    x[..., 500:540] = np.nan
    gf = rstools.GaussFill(window=8)
    np.testing.assert_allclose(to_cpu(gf.fill(to_gpu(x))), gf.fill(x), rtol=1e-4, atol=1e-5)


def test_lowpass_cosine_parity():
    freq = np.fft.rfftfreq(100_000, d=1e-5)
    # GPU and CPU cos differ in the last bit (~1e-16), so compare with a tolerance
    np.testing.assert_allclose(to_cpu(rstools.lowpass_cosine(to_gpu(freq), 2000.0, 300.0)),
                               rstools.lowpass_cosine(freq, 2000.0, 300.0), rtol=0, atol=1e-12)
