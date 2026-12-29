"""Limiting separations derived from contrast curves."""
import numpy as np

from triceratops.funcs import separation_at_contrast


def test_undetectable_companions_are_not_ruled_out():
    seps, contrasts = np.array([0.1, 0.5, 1.2]), np.array([3.0, 5.0, 6.0])
    # 7 mag is fainter than anything this image could have shown
    assert separation_at_contrast(np.array([7.0]), seps, contrasts)[0] == 2.2
    # an image that extends beyond 2.2 arcsec
    assert separation_at_contrast(np.array([7.0]), 4*seps, contrasts)[0] == 4.8


def test_detectable_companions_unchanged():
    seps, contrasts = np.array([0.1, 0.5, 1.2]), np.array([3.0, 5.0, 6.0])
    got = separation_at_contrast(np.array([1.0, 4.0, 5.5]), seps, contrasts)
    assert np.allclose(got, [0.1, 0.3, 0.85])


def test_non_monotonic_curve():
    seps = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    contrasts = np.array([2.0, 5.0, 4.0, 4.5, 6.0])
    # 4.4 mag companions can hide around 0.3 arcsec
    got = separation_at_contrast(np.array([4.4]), seps, contrasts)[0]
    assert 0.3 < got < 0.4
    # the order of the rows does not matter
    assert got == separation_at_contrast(
        np.array([4.4]), seps[::-1], contrasts[::-1]
        )[0]
