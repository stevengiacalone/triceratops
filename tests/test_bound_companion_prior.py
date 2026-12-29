"""Bound-companion frequency vs. a numerical integral of Eq. 23 of
Moe & Di Stefano (2017)."""
import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u

from triceratops.priors import lnprior_bound_EB, lnprior_bound_TP


def _frequency(logP_min, logP_max, M_s):
    lm = np.log10(max(M_s, 1.0))
    f1 = 0.020 + 0.04*lm + 0.07*lm**2
    f2 = 0.039 + 0.07*lm + 0.01*lm**2
    f3 = 0.078 - 0.05*lm + 0.04*lm**2
    alpha, dlogP = 0.018, 0.7
    x = np.linspace(logP_min, max(logP_min, min(logP_max, 8.0)), 200001)
    f = np.select(
        [x < 1, x < 2, x < 3.4, x < 5.5],
        [f1, f1 + (x-1)*(f2 - f1 - alpha*dlogP), f2 + alpha*(x - 2.7),
         f2 + alpha*dlogP + (x-3.4)/2.1*(f3 - f2 - alpha*dlogP)],
        f3*np.exp(-0.3*(x - 5.5))
        )
    freq = np.sum(0.5*(f[1:] + f[:-1])*np.diff(x))
    return freq if M_s >= 1 else freq*(0.65 + 0.35*M_s)


@pytest.mark.parametrize("func, logP_min",
                         [(lnprior_bound_TP, 3.4), (lnprior_bound_EB, 1.0)])
@pytest.mark.parametrize("M_s", [1.0, 1.5])
@pytest.mark.parametrize("logP_target", [3.8, 4.5, 5.5])
def test_segment_3p4_to_5p5_matches_moe_distefano(func, logP_min, M_s, logP_target):
    P = (10**logP_target) * u.day
    a = (const.G * M_s * const.M_sun * P**2 / (4*np.pi**2))**(1/3)
    sep = (a.to(u.au).value) / 50.0  # 20 mas parallax
    expected = _frequency(logP_min, logP_target, M_s)
    got = np.exp(func(M_s, 20.0, np.array([sep])))[0]
    assert np.isclose(got, expected, rtol=2e-3)


def test_segment_boundary_at_3p4_returns_finite():
    # log10(P) ~ 3.4000001 for M_s = 1.0, plx = 10 mas (issue #54)
    val = lnprior_bound_TP(1.0, 10.0, np.array([0.036163277340031968]))[0]
    assert np.isfinite(val)


@pytest.mark.parametrize("func, logP_min",
                         [(lnprior_bound_TP, 3.4), (lnprior_bound_EB, 1.0)])
@pytest.mark.parametrize("M_s", [0.3, 0.8, 1.0, 1.5])
@pytest.mark.parametrize("sep", [0.2, 0.5, 2.2])
def test_matches_moe_distefano(func, logP_min, M_s, sep):
    M_comp = 0.5*M_s
    a = 50*sep*u.au  # 20 mas parallax
    P = np.sqrt(4*np.pi**2*a**3/(const.G*(M_s + M_comp)*const.M_sun))
    expected = _frequency(logP_min, np.log10(P.to(u.day).value), M_s)
    got = np.exp(
        func(M_s, 20.0, np.array([sep]), np.array([M_comp]))
        )[0]
    assert np.isclose(got, expected, rtol=2e-3)


@pytest.mark.parametrize("func, logP_min",
                         [(lnprior_bound_TP, 3.4), (lnprior_bound_EB, 1.0)])
@pytest.mark.parametrize("M_s", [0.3, 0.8])
def test_low_mass_primary_uses_actual_mass_in_kepler_law(func, logP_min, M_s):
    sep = 0.5
    a = 50*sep*u.au  # 20 mas parallax
    P = np.sqrt(4*np.pi**2*a**3/(const.G*M_s*const.M_sun))
    expected = _frequency(logP_min, np.log10(P.to(u.day).value), M_s)
    got = np.exp(func(M_s, 20.0, np.array([sep])))[0]
    assert np.isclose(got, expected, rtol=2e-3)


@pytest.mark.parametrize("func", [lnprior_bound_TP, lnprior_bound_EB])
@pytest.mark.parametrize("plx", [-0.05, 0.0])
def test_nonpositive_parallax_is_treated_like_a_missing_one(func, plx):
    sep = np.array([2.2])
    assert np.isfinite(func(1.0, plx, sep))[0]
    assert func(1.0, plx, sep) == func(1.0, np.nan, sep)
