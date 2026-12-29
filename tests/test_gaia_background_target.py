"""The Gaia field-star population must not contain the target itself, and
its J/H/Ks magnitudes must be consistent with the observed G magnitude."""
from unittest import mock

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.heavy


def _query(tmp_path, monkeypatch, **kwargs):
    from astropy.table import Table
    from triceratops import funcs

    # row 0: the target, moved by 16 yr of proper motion; row 1: a red
    # giant at 2 kpc; row 2: a dwarf with the target's colour
    table = Table({
        "phot_g_mean_mag": [11.32, 12.0, 15.0],
        "phot_bp_mean_mag": [11.85, 12.6, 15.53],
        "phot_rp_mean_mag": [10.69, 11.3, 14.37],
        "parallax": [8.16, 0.5, 1.0],
        "parallax_over_error": [400.0, 30.0, 20.0],
        "ra": [10.0 + 1.6/3600/np.cos(np.radians(60.0)), 10.05, 10.0],
        "dec": [60.0, 60.02, 60.0 + 2.0/3600],
        "pmra": [100.0, 0.0, 0.0],
        "pmdec": [0.0, 0.0, 0.0],
        })
    monkeypatch.chdir(tmp_path)
    with mock.patch("astroquery.gaia.Gaia") as G:
        G.launch_job.return_value.get_results.return_value = table
        fname = funcs.query_gaia_background(
            10.0, 60.0, 42, verbose=0, **kwargs
            )
    return pd.read_csv(tmp_path / fname)


def test_target_is_excluded(tmp_path, monkeypatch):
    assert len(_query(tmp_path, monkeypatch)) == 3
    df = _query(tmp_path, monkeypatch, Tmag=10.73)
    assert len(df) == 2
    assert df["TESS"].min() > 11.0


def test_target_is_excluded_with_masked_pm(tmp_path, monkeypatch):
    from astropy.table import MaskedColumn, Table
    from triceratops import funcs

    table = Table({
        "phot_g_mean_mag": [11.32, 15.0],
        "phot_bp_mean_mag": [11.85, 15.53],
        "phot_rp_mean_mag": [10.69, 14.37],
        "ra": [10.0, 10.05],
        "dec": [60.0, 60.02],
        "pmra": MaskedColumn([0.0, 1e20], mask=[False, True]),
        "pmdec": MaskedColumn([0.0, 1e20], mask=[False, True]),
        })
    monkeypatch.chdir(tmp_path)
    with mock.patch("astroquery.gaia.Gaia") as G:
        G.launch_job.return_value.get_results.return_value = table
        fname = funcs.query_gaia_background(
            10.0, 60.0, 42, verbose=0, Tmag=10.73
            )
    df = pd.read_csv(tmp_path / fname)
    assert len(df) == 1
    assert df["TESS"].min() > 11.0


def test_near_infrared_magnitudes_of_giants(tmp_path, monkeypatch):
    df = _query(tmp_path, monkeypatch)
    # G - Ks is ~2 for these colours, whatever the distance
    assert np.all(np.abs(np.array([11.32, 12.0, 15.0]) - df["Ks"] - 2.1) < 0.5)
