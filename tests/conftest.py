import numpy as np
import pytest

import rstools

BACKENDS = [pytest.param("numpy", id="cpu")]
if rstools.HAS_GPU:
    BACKENDS.append(pytest.param("cupy", id="gpu", marks=pytest.mark.gpu))


@pytest.fixture(params=BACKENDS)
def xp(request):
    """Array module for the backend under test (numpy always; cupy if a GPU is present)."""
    if request.param == "cupy":
        import cupy

        return cupy
    return np


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


requires_gpu = pytest.mark.skipif(not rstools.HAS_GPU, reason="no CUDA GPU available")
