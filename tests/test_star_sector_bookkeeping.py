"""The per-sector pixel coordinates stay aligned with .stars and .sectors."""
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.heavy


def _target(Tmags, columns):
    from triceratops.triceratops import target

    tgt = target.__new__(target)
    n = len(Tmags)
    tgt.sectors = np.array([1])
    tgt.stars = pd.DataFrame({
        "ID": [str(i + 1) for i in range(n)], "Tmag": Tmags,
        "mass": 1.0, "rad": 1.0, "Teff": 5700.0, "plx": 10.0,
        })
    tgt.pix_coords = [np.array([[c, 100.0] for c in columns])]
    return tgt


def test_remove_star_before_calc_depths():
    tgt = _target([10.0, 12.0, 11.0], [100.0, 101.0, 108.0])
    tgt.remove_star(2)
    tgt.calc_depths(0.005)
    ref = _target([10.0, 11.0], [100.0, 108.0])
    ref.calc_depths(0.005)
    assert np.allclose(tgt.stars["fluxratio"], ref.stars["fluxratio"])
    assert np.allclose(tgt.stars["tdepth"], ref.stars["tdepth"])
