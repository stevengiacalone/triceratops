"""The per-sector pixel coordinates stay aligned with .stars and .sectors."""
from unittest import mock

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


def test_wrong_number_of_apertures():
    tgt = _target([10.0, 12.0], [100.0, 101.0])
    ap = np.array([[100, 100], [101, 100]])
    with pytest.raises(ValueError, match="2 apertures"):
        tgt.calc_depths(0.005, [ap, ap])


def test_failed_sector_is_dropped():
    from astropy.table import Table
    import triceratops.triceratops as tr
    from astropy.io import fits

    columns = [
        "ID", "Tmag", "Vmag", "GAIAmag", "gaiabp", "gaiarp", "Jmag", "Hmag",
        "Kmag", "ebv", "ra", "dec", "mass", "rad", "Teff", "logg", "plx",
        "disposition", "duplicate_id"
        ]
    tic = Table({c: [1.0] for c in columns})
    header = fits.Header({
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 11.0,
        "CRPIX2": 11.0, "CRVAL1": 1.0, "CRVAL2": 1.0, "CDELT1": -0.0058,
        "CDELT2": 0.0058
        })
    flux = fits.BinTableHDU.from_columns(
        [fits.Column("FLUX", "484E", dim="(22,22)",
                     array=np.ones((2, 22, 22)))]
        )
    flux.header["1CRV4P"], flux.header["2CRV4P"] = 500, 600
    cutout = mock.Mock(hdu=[None, flux, fits.ImageHDU(header=header)])

    flux_bad_hdr = fits.BinTableHDU.from_columns(
        [fits.Column("FLUX", "484E", dim="(22,22)",
                     array=np.ones((2, 22, 22)))]
        )
    cutout_bad_hdr = mock.Mock(
        hdu=[None, flux_bad_hdr, fits.ImageHDU(header=header)]
        )

    def search(target, sector):
        if sector == 3:
            raise RuntimeError("502")
        res = mock.Mock()
        res.download_all.return_value = [
            cutout_bad_hdr if sector == 5 else cutout
            ]
        return res

    with mock.patch.object(tr.Catalogs, "query_object", return_value=tic), \
            mock.patch.object(tr.lightkurve, "search_tesscut", search):
        tgt = tr.target(1, np.array([3, 4, 5]), trilegal_fname="none.csv")
    assert list(tgt.sectors) == [4]
    assert len(tgt.pix_coords) == len(tgt.TESS_images) == 1
