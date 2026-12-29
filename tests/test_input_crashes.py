"""Valid inputs that used to raise an exception in TRICERATOPS functions."""
import numpy as np
import pandas as pd
import pytest

time, flux = np.linspace(-0.1, 0.1, 20), np.ones(20)


@pytest.mark.heavy
@pytest.mark.parametrize("P_orb", [np.float64(3.0), np.float32(3.0),
                                   np.array(3.0), 3])
def test_scalar_period_types(P_orb):
    from triceratops.marginal_likelihoods import lnZ_TTP
    lnZ = lnZ_TTP(time, flux, 1e-3, P_orb, 1.0, 1.0, 5700.0, 0.0,
                  N=2000, parallel=True, nsamples=1)["lnZ"]
    assert np.isfinite(lnZ)


@pytest.mark.heavy
def test_hot_target():
    from triceratops.marginal_likelihoods import lnZ_SEB
    np.random.seed(0)
    res, res_twin = lnZ_SEB(
        time, flux, 1e-3, 3.0, 3.2, 2.7, 12000.0, 0.0, 5.0, N=20000,
        parallel=True, nsamples=1
        )
    assert np.isfinite(res["lnZ"]) and np.isfinite(res_twin["lnZ"])


@pytest.mark.heavy
def test_molusc_file(tmp_path):
    from triceratops.marginal_likelihoods import lnZ_PTP
    fname = tmp_path / "molusc.csv"
    pd.DataFrame({
        "semi-major axis(AU)": np.full(500, 50.0), "eccentricity": 0.0,
        "mass ratio": np.linspace(0.05, 1, 500),
        }).to_csv(fname)
    lnZ = lnZ_PTP(time, flux, 1e-3, 3.0, 1.0, 1.0, 5700.0, 0.0, 10.0,
                  N=1000, parallel=True, nsamples=1,
                  molusc_file=str(fname))["lnZ"]
    assert np.isfinite(lnZ)
