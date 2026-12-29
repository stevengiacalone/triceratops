"""The chance-alignment prior is the density of field stars times the
area of the circle within which they would be unresolved."""
import numpy as np

from triceratops.priors import lnprior_background


def test_matches_star_counts_in_a_random_field():
    rng = np.random.default_rng(0)
    side = np.sqrt(0.1)*3600  # arcsec
    N_comp, sep = 20000, 60.0
    stars = rng.uniform(0, side, (N_comp, 2))
    centers = rng.uniform(sep, side - sep, (500, 2))
    counts = [
        np.sum(np.sum((stars - c)**2, axis=1) < sep**2) for c in centers
        ]
    expected = np.exp(lnprior_background(N_comp, np.array([sep])))[0]
    assert np.isclose(np.mean(counts), expected, rtol=0.03)
