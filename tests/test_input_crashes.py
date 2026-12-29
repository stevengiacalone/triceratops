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


def _background(tmp_path, n):
    fname = tmp_path / "background.csv"
    pd.DataFrame({
        "Mact": np.full(n, 0.8), "logg": 4.5, "logTe": 3.7, "[M/H]": 0.0,
        "TESS": np.linspace(12, 13, n), "J": 12.0, "H": 12.0, "Ks": 12.0,
        }).to_csv(fname, index=False)
    return str(fname)


@pytest.mark.heavy
def test_all_field_stars_are_drawn(tmp_path):
    from triceratops.marginal_likelihoods import lnZ_DEB, lnZ_DTP
    for func in (lnZ_DTP, lnZ_DEB):
        for n in (1, 2):
            np.random.seed(0)
            res = func(
                time, flux, 1e-3, 3.0, 1.0, 1.0, 5700.0, 0.0, 10.0, 9.0, 9.0,
                9.0, _background(tmp_path, n), N=20000, parallel=True,
                nsamples=1
                )
            res = res[0] if isinstance(res, tuple) else res
            assert len(np.unique(res["fluxratio_comp"])) == n


@pytest.mark.heavy
def test_single_eclipsing_draw():
    from triceratops.likelihoods import Rsun, lnL_EB_p, lnL_TP_p
    params = [0.3, 0.001, 3.0, 89.0, 10*Rsun, 1.0, 0.4, 0.2, 0.0, 0.0, 0.0]
    one = [np.full(1, p) for p in params]
    two = [np.full(2, p) for p in params]
    assert lnL_EB_p(time, flux, 1e-2, *one)[0] == pytest.approx(
        lnL_EB_p(time, flux, 1e-2, *two)[0])
    del one[1], two[1]
    assert lnL_TP_p(time, flux, 1e-2, *one)[0] == pytest.approx(
        lnL_TP_p(time, flux, 1e-2, *two)[0])


def test_save_trilegal(tmp_path, monkeypatch):
    from triceratops.funcs import save_trilegal
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output.dat").write_text(
        "Mact logg logTe [M/H] TESS J H Ks\n0.8 4.5 3.7 0.0 15 14 13 13\n"
        "#TRILEGAL normally terminated\n"
        )
    fname = save_trilegal(str(tmp_path / "output.dat"), 1)
    assert float(pd.read_csv(fname)["logg"][0]) == 4.5
