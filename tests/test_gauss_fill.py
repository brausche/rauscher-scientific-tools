"""Tests of GaussFill. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

import rstools
from rstools import GaussFill, to_cpu


def test_valid_samples_unchanged_and_nans_filled(xp, rng):
    D = rng.normal(size=(3, 4, 500)).astype(np.float32)
    D[..., 100:110] = np.nan
    out = to_cpu(GaussFill(window=5).fill(xp.asarray(D)))
    assert out.dtype == np.float32 and out.shape == D.shape
    good = ~np.isnan(D)
    np.testing.assert_array_equal(out[good], D[good])
    assert not np.isnan(out).any()


def test_input_not_modified(xp, rng):
    D = rng.normal(size=200).astype(np.float32)
    D[50:60] = np.nan
    Dx = xp.asarray(D)
    GaussFill(window=5).fill(Dx)
    assert np.isnan(to_cpu(Dx)[50:60]).all()


def test_constant_and_linear_signals(xp):
    gf = GaussFill(window=4)
    c = np.full(300, 7.0, np.float32)
    c[100:105] = np.nan
    np.testing.assert_allclose(to_cpu(gf.fill(xp.asarray(c))), 7.0, rtol=1e-5)
    # In a straight line, the center of a symmetric gap is filled exactly. (Elsewhere
    # in the gap, a weighted average leans toward the side with more valid data.)
    line = np.arange(300, dtype=np.float32)
    line[148:153] = np.nan
    np.testing.assert_allclose(to_cpu(gf.fill(xp.asarray(line)))[150], 150.0, rtol=1e-5)


def test_ends_do_not_wrap_around(xp):
    D = np.zeros(400, np.float32)
    D[-20:] = 1000.0     # large values at the end ...
    D[0:3] = np.nan      # ... must not leak into a gap at the start
    out = to_cpu(GaussFill(window=5).fill(xp.asarray(D)))
    np.testing.assert_allclose(out[0:3], 0.0, atol=1e-3)


def test_long_gap_uses_fill_value(xp):
    D = np.ones(1000, np.float32)
    D[200:800] = np.nan                       # far longer than the kernel
    out = to_cpu(GaussFill(window=5).fill(xp.asarray(D)))
    assert out[500] == 0.0                    # default fill_value
    np.testing.assert_allclose(out[200], 1.0, rtol=1e-5)   # gap edges use nearby data
    out = to_cpu(GaussFill(window=5, fill_value=np.nan).fill(xp.asarray(D)))
    assert np.isnan(out[500])


def test_integer_input(xp):
    out = GaussFill(window=3).fill(xp.arange(50, dtype=xp.int16))
    assert out.dtype == np.float32


def test_kernel_reused(xp):
    gf = GaussFill(window=5)
    D = xp.zeros((2, 128), dtype=xp.float32)
    gf.fill(D)
    gf.fill(D)
    assert len(gf._kernels) == 1


def test_bad_window():
    with pytest.raises(ValueError):
        GaussFill(window=0)


def test_exported():
    assert "GaussFill" in rstools.__all__
