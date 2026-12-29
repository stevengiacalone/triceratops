"""Valid inputs that used to raise an exception in TRICERATOPS functions."""
import numpy as np
import pandas as pd
import pytest

time, flux = np.linspace(-0.1, 0.1, 20), np.ones(20)


@pytest.mark.heavy
def test_hot_target():
    from triceratops.marginal_likelihoods import lnZ_SEB
    np.random.seed(0)
    res, res_twin = lnZ_SEB(
        time, flux, 1e-3, 3.0, 3.2, 2.7, 12000.0, 0.0, 5.0, N=20000,
        parallel=True, nsamples=1
        )
    assert np.isfinite(res["lnZ"]) and np.isfinite(res_twin["lnZ"])
