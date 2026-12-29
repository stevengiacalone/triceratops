"""calc_probs() must always evaluate the target, never a neighbour in its
place, and must flag a result that was not computed."""
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.heavy


def _target(Tmags, plx=10.0):
    from triceratops.triceratops import target

    tgt = target.__new__(target)
    n = len(Tmags)
    tgt.ID, tgt.mission, tgt.sectors = 1, "TESS", np.array([1])
    tgt.stars = pd.DataFrame({
        "ID": [str(i + 1) for i in range(n)], "Tmag": Tmags,
        "Jmag": 10.0, "Hmag": 10.0, "Kmag": 10.0, "ra": 0.0, "dec": 0.0,
        "mass": 1.0, "rad": 1.0, "Teff": 5700.0, "plx": plx,
        })
    tgt.pix_coords = [np.array([[100.0 + 2*i, 100.0] for i in range(n)])]
    tgt.trilegal_fname = tgt.trilegal_url = None
    return tgt


def test_target_too_faint_to_host_the_signal():
    tgt = _target([16.0, 10.0])
    time = np.linspace(-0.1, 0.1, 30)
    flux = 1 - 0.02*(np.abs(time) < 0.04)
    tgt.calc_depths(0.02, dilution_corrected=False)
    assert tgt.stars["tdepth"].values[0] == 0  # would need a depth > 1
    np.random.seed(0)
    tgt.calc_probs(
        time, flux, 2e-4, 3.0, N=20000, parallel=True, verbose=0,
        dilution_corrected=False, nsamples=1
        )
    assert set(tgt.probs["ID"][:15]) == {1}
    assert set(tgt.probs["ID"][15:]) == {2}
    assert tgt.FPP > 0.99 and tgt.NFPP > 0.99


def test_missing_target_parameters_flagged():
    tgt = _target([10.0, 12.0], plx=np.nan)
    time = np.linspace(-0.1, 0.1, 30)
    tgt.calc_depths(0.001)
    with pytest.warns(RuntimeWarning):
        tgt.calc_probs(
            time, np.ones(30), 1e-3, 3.0, N=1000, parallel=True, verbose=0
            )
    assert tgt.FPP_degenerate
