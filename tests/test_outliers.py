"""Tests of flag_outliers. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

import rstools
from rstools import flag_outliers, to_cpu


def one_over_f(rng, shape, scale=0.3):
    """Random-walk (1/f-like) noise plus white noise along the last axis."""
    return (np.cumsum(rng.normal(size=shape), axis=-1) * scale + rng.normal(size=shape)).astype(np.float32)


def plus_shape(ny, row_len, r, c):
    """Expected flags around one outlier at (row r, column c)."""
    m = np.zeros((ny, row_len), bool)
    m[r, max(c - 1, 0):c + 2] = True
    m[max(r - 1, 0):r + 2, c] = True
    return m


def test_flags_spike_and_neighbors(xp, rng):
    nz, n_out, ny, row_len = 3, 2, 64, 128
    x = one_over_f(rng, (nz, n_out, ny * row_len))
    x[1, 0, 20 * row_len + 50] += 40
    flags = to_cpu(flag_outliers(xp.asarray(x), row_len))
    assert flags.dtype == bool and flags.shape == x.shape
    expected = np.zeros((nz, n_out, ny, row_len), bool)
    expected[1, 0] = plus_shape(ny, row_len, 20, 50)
    np.testing.assert_array_equal(flags.reshape(expected.shape), expected)


def test_flags_stay_within_row(xp, rng):
    ny, row_len = 32, 64
    x = one_over_f(rng, (1, ny * row_len))
    x[0, 10 * row_len + row_len - 1] -= 50          # last sample of row 10
    flags = to_cpu(flag_outliers(xp.asarray(x), row_len)).reshape(ny, row_len)
    np.testing.assert_array_equal(flags, plus_shape(ny, row_len, 10, row_len - 1))
    assert not flags[11, 0]                          # no spill onto the start of row 11


def test_strong_1f_alone_is_not_flagged(xp, rng):
    x = one_over_f(rng, (2, 4, 64 * 128), scale=2.0)
    assert not to_cpu(flag_outliers(xp.asarray(x), 128)).any()


def test_nan_input(xp, rng):
    ny, row_len = 32, 64
    x = one_over_f(rng, (1, ny * row_len))
    x[0, 100:110] = np.nan
    x[0, 5 * row_len + 30] += 40
    flags = to_cpu(flag_outliers(xp.asarray(x), row_len)).reshape(ny, row_len)
    np.testing.assert_array_equal(flags, plus_shape(ny, row_len, 5, 30))


def test_row_len_must_divide(xp):
    with pytest.raises(ValueError):
        flag_outliers(xp.zeros((2, 100), dtype=xp.float32), row_len=64)


def test_exported():
    assert "flag_outliers" in rstools.__all__
