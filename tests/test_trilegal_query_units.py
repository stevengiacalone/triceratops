"""query_TRILEGAL must send RA to TRILEGAL in hours (the form's eq_alpha
field is labelled "h"), not in the degrees used everywhere else.

Runs offline: the browser is replaced by a stand-in that serves a minimal
copy of the form and records what would be submitted.
"""
from __future__ import annotations

import mechanicalsoup
import pytest

from triceratops import funcs

_FIELDS = ("gal_coord", "eq_alpha", "eq_delta", "field", "photsys_file",
           "icm_lim", "mag_lim", "binary_kind")
_FORM = ("<html><body><form method=post action=x>"
         + "".join(f'<input name={n} value="">' for n in _FIELDS)
         + "</form></body></html>")


def _submitted(monkeypatch, ra, dec):
    sent = {}

    class _Spy(mechanicalsoup.StatefulBrowser):
        def open(self, url, *args, **kwargs):
            return self.open_fake_page(_FORM, url=url)

        def submit_selected(self, *args, **kwargs):
            form = self.get_current_form().form
            sent.update({i.get("name"): i.get("value")
                         for i in form.find_all("input")})
            raise RuntimeError("stop before network")

    monkeypatch.setattr(funcs, "StatefulBrowser", _Spy)
    funcs.query_TRILEGAL(ra, dec, verbose=0)
    return sent


@pytest.mark.parametrize("ra_deg", [0.0, 41.18849, 180.0, 353.06, 359.999])
def test_eq_alpha_is_in_hours(monkeypatch, ra_deg):
    sent = _submitted(monkeypatch, ra_deg, -32.21091)
    assert sent["gal_coord"] == "2"
    assert float(sent["eq_alpha"]) == pytest.approx((ra_deg / 15.0) % 24.0)
    assert 0.0 <= float(sent["eq_alpha"]) < 24.0
    assert float(sent["eq_delta"]) == pytest.approx(-32.21091)
