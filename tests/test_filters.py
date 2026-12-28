"""Tests of cosine_lowpass. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

import rstools
from rstools import cosine_lowpass, to_cpu


def test_passband_stopband_and_center(xp):
    freq = xp.linspace(0, 10_000, 10_001)
    f = to_cpu(cosine_lowpass(freq, f_cut=4000.0, width=1000.0))
    nu = to_cpu(freq)
    assert f.dtype == np.float64 and f.shape == nu.shape
    assert (f[nu <= 3500] == 1.0).all()
    assert (f[nu >= 4500] == 0.0).all()
    np.testing.assert_allclose(f[nu == 4000], 0.5)
    np.testing.assert_allclose(f[nu == 3750], (1 + np.cos(np.pi / 4)) / 2)


def test_monotonic_and_smooth_at_band_edges(xp):
    freq = xp.linspace(0, 10_000, 100_001)
    f = to_cpu(cosine_lowpass(freq, f_cut=5000.0, width=2000.0))
    slope = np.diff(f)
    assert (slope <= 0).all()                        # never rises
    # zero slope at both edges of the transition: no kink
    i_lo, i_hi = 40_000, 60_000                      # 4000 Hz and 6000 Hz
    assert abs(slope[i_lo]) < 1e-6 and abs(slope[i_hi - 1]) < 1e-6
    np.testing.assert_allclose(abs(slope[50_000]), np.pi / 2 * 0.1 / 2000)  # steepest in the middle


def test_negative_frequencies_use_absolute_value(xp):
    freq = xp.asarray(np.fft.fftfreq(1000, d=1e-5))
    f = to_cpu(cosine_lowpass(freq, f_cut=10_000.0, width=4000.0))
    np.testing.assert_array_equal(f[1:500], f[999:500:-1])


def test_zero_width_is_a_sharp_cutoff(xp):
    freq = xp.asarray([0.0, 999.0, 1000.0, 1001.0])
    np.testing.assert_array_equal(to_cpu(cosine_lowpass(freq, 1000.0, 0.0)), [1, 1, 0.5, 0])


def test_rejects_bad_parameters(xp):
    freq = xp.linspace(0, 1, 11)
    with pytest.raises(ValueError):
        cosine_lowpass(freq, f_cut=0.5, width=-0.1)
    with pytest.raises(ValueError):
        cosine_lowpass(freq, f_cut=0.1, width=0.4)   # band would extend below zero


def test_exported():
    assert "cosine_lowpass" in rstools.__all__
