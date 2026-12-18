"""Tests for the map utilities in ``Vaanam/utils/mapops.py``.

Test index:
    test_gauss_maps_default_lmax: maps can be drawn at the default lmax = 2 * NSIDE
    (the alms used to be sized for lmax = NSIDE) and at lmax = NSIDE.
    test_gauss_maps_recover_input_spectra: the drawn maps have the input auto-spectra
    and no cross-correlation between uncorrelated maps.
"""

import numpy as np
import healpy as hp
import pytest

import Vaanam as vnm
from Vaanam.utils import sht


NSIDE = 64


def _cls(lmax, amp):
    ell = np.arange(lmax + 1)
    cl  = amp * (ell + 10.)**-1.5; cl[:2] = 0
    return cl


@pytest.mark.parametrize('lmax', [None, NSIDE])
def test_gauss_maps_default_lmax(lmax):
    L    = 2 * NSIDE if lmax is None else lmax
    maps = vnm.utils.MakeGaussMaps(np.array([_cls(L, 1.), _cls(L, 2.)]), NSIDE, seed = 1, lmax = lmax).go()
    assert maps.shape == (2, hp.nside2npix(NSIDE))
    assert np.all(np.isfinite(maps))


def test_gauss_maps_recover_input_spectra():
    lmax = 2 * NSIDE
    cls  = np.array([_cls(lmax, 1.), _cls(lmax, 2.)])
    meas = np.zeros((3, lmax + 1))
    for seed in range(4):
        maps  = vnm.utils.MakeGaussMaps(cls, NSIDE, seed = seed, lmax = lmax).go()
        meas += np.array([sht.anafast(maps[0], lmax = lmax), sht.anafast(maps[1], lmax = lmax),
                          sht.anafast(maps[0], maps[1], lmax = lmax)]) / 4

    band = slice(10, NSIDE)
    for i in range(2):
        assert abs(meas[i][band].sum() / cls[i][band].sum() - 1) < 0.05
    assert abs(meas[2][band].sum()) < 0.05 * np.sqrt(cls[0][band].sum() * cls[1][band].sum())
