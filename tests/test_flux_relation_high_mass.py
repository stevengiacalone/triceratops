"""flux_relation() above the last spline node."""
import numpy as np
import pytest

from triceratops.funcs import flux_relation


@pytest.mark.parametrize("filt", ["TESS", "J", "H", "K"])
def test_high_masses_follow_the_dwarf_sequence(filt):
    masses = np.array([1.0, 3.0, 3.5, 4.0, 5.0, 8.0])
    dmag = 2.5*np.log10(flux_relation(masses, filt)/flux_relation(
        np.array([1.0]), filt))
    assert np.all(np.diff(dmag) >= 0)
    # 5 M_sun: ~5.5-6 mag brighter than the Sun
    assert 4 < dmag[4] < 8
