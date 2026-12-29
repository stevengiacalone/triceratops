"""Bound-companion frequency vs. a numerical integral of Eq. 23 of
Moe & Di Stefano (2017)."""
import numpy as np
import pytest

from triceratops.priors import lnprior_bound_EB, lnprior_bound_TP


@pytest.mark.parametrize("func", [lnprior_bound_TP, lnprior_bound_EB])
@pytest.mark.parametrize("plx", [-0.05, 0.0])
def test_nonpositive_parallax_is_treated_like_a_missing_one(func, plx):
    sep = np.array([2.2])
    assert np.isfinite(func(1.0, plx, sep))[0]
    assert func(1.0, plx, sep) == func(1.0, np.nan, sep)
