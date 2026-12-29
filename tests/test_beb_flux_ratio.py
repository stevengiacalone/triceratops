"""The flux of a background EB must follow from the flux of its host star."""
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.heavy


@pytest.mark.parametrize("filt", [None, "K"])
@pytest.mark.parametrize("M_s", [0.3, 1.0])
def test_eb_to_host_flux_ratio_is_independent_of_the_target(
        tmp_path, M_s, filt):
    from triceratops.funcs import flux_relation
    from triceratops.marginal_likelihoods import lnZ_BEB

    fname = tmp_path / "background.csv"
    pd.DataFrame({
        "Mact": np.full(20, 1.0), "logg": 4.44, "logTe": 3.76,
        "[M/H]": 0.0, "TESS": 14.0, "J": 13.5, "H": 13.2, "Ks": 13.1,
        }).to_csv(fname, index=False)
    cc_file = None
    if filt is not None:
        cc_file = tmp_path / "cc.csv"
        np.savetxt(cc_file, [[0.1, 1.0], [2.0, 8.0]], delimiter=",")
    time = np.linspace(-0.1, 0.1, 20)
    np.random.seed(0)
    res, res_twin = lnZ_BEB(
        time, np.ones(20), 1e-3, 3.0, M_s, M_s, 4000.0,
        12.0, 11.0, 10.5, 10.4, str(fname), cc_file, filt or "TESS",
        N=20000, parallel=True, nsamples=1
        )
    for r in (res, res_twin):
        F_EB = r["fluxratio_EB"]/(1 - r["fluxratio_EB"])
        F_host = r["fluxratio_comp"]/(1 - r["fluxratio_comp"])
        expected = flux_relation(r["M_EB"])/flux_relation(r["M_s"])
        assert np.allclose(F_EB/F_host, expected, rtol=1e-10)
