"""Tests for the spherical-harmonic transforms in ``utils/sht.py``.

The ducc0 tests are skipped when ducc0 is not installed.

Test index:
    test_backend_switching: get/set_backend and the use_backend context manager, which restores
    the previous backend even if its block raises.
    test_healpy_backend_matches_healpy: the healpy backend is healpy with iter = 0 and pixel weights.
    test_no_pixel_weights_below_nside_32: analysis below NSIDE 32 raises (no pixel weights exist).
    test_ducc0_analysis_matches_healpy: ducc0 analysis with the HEALPix pixel weights equals healpy's,
    for scalar and polarized maps with UNSEEN pixels, at NSIDE 32, 64 and 128.
    test_ducc0_synthesis_matches_healpy: scalar, polarized, pixel-window, first-derivative and
    spin 1-5 synthesis agree between backends.
    test_ducc0_spectra_and_smoothing_match_healpy: anafast and smoothing agree between backends.
"""

import numpy as np
import healpy as hp
import pytest

from Vaanam.utils import sht

needs_ducc = pytest.mark.skipif('ducc0' not in sht.available_backends(), reason = 'ducc0 is not installed')


def _close(a, b, tol = 1e-10):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert np.max(np.abs(a - b)) <= tol * np.max(np.abs(b))


def _maps(nside, n, seed = 0):
    """White noise maps: every pixel (and so every pixel weight) contributes to every alm."""
    return np.random.default_rng(seed).standard_normal((n, hp.nside2npix(nside)))


def _alms(lmax, n, seed = 1):
    ell = np.arange(lmax + 1)
    np.random.seed(seed)
    return np.array([hp.synalm(1. / (ell + 1.)**2, lmax = lmax, verbose = False) for _ in range(n)])


def test_backend_switching():
    default = sht.get_backend()
    assert default == ('ducc0' if 'ducc0' in sht.available_backends() else 'healpy')
    with sht.use_backend('healpy'):
        assert sht.get_backend() == 'healpy'
    assert sht.get_backend() == default
    with pytest.raises(RuntimeError):
        with sht.use_backend('healpy'):
            raise RuntimeError
    assert sht.get_backend() == default
    with pytest.raises(ValueError):
        sht.set_backend('libsharp')


def test_healpy_backend_matches_healpy():
    """The healpy backend is healpy, with iter = 0 and pixel weights for the analysis."""
    m = _maps(32, 3)
    with sht.use_backend('healpy'):
        _close(sht.map2alm(m[0], lmax = 64), hp.map2alm(m[0], lmax = 64, iter = 0, use_pixel_weights = True))
        _close(sht.map2alm(m, lmax = 64), hp.map2alm(m, lmax = 64, iter = 0, use_pixel_weights = True))
        _close(sht.anafast(m[0], m[1], lmax = 64), hp.anafast(m[0], m[1], lmax = 64, iter = 0, use_pixel_weights = True))


def test_no_pixel_weights_below_nside_32():
    for backend in sht.available_backends():
        with sht.use_backend(backend), pytest.raises(ValueError):
            sht.map2alm(np.zeros(hp.nside2npix(16)))


@needs_ducc
@pytest.mark.parametrize('nside', [32, 64, 128])
def test_ducc0_analysis_matches_healpy(nside):
    """ducc0 analysis with the HEALPix pixel weights reproduces healpy's iter = 0 pixel-weight analysis."""
    lmax = 2 * nside
    m    = _maps(nside, 3, seed = nside)
    m[1, ::97] = hp.UNSEEN                                  #UNSEEN pixels count as zero in both
    for kwargs in [dict(), dict(pol = False)]:
        with sht.use_backend('healpy'): ref = sht.map2alm(m, lmax = lmax, **kwargs)
        with sht.use_backend('ducc0'):  new = sht.map2alm(m, lmax = lmax, **kwargs)
        _close(new, ref)
    with sht.use_backend('healpy'): ref = sht.map2alm(m[0])
    with sht.use_backend('ducc0'):  new = sht.map2alm(m[0])
    _close(new, ref)


@needs_ducc
def test_ducc0_synthesis_matches_healpy():
    nside, lmax = 64, 128
    a = _alms(lmax, 3)
    out = {}
    for backend in ['healpy', 'ducc0']:
        with sht.use_backend(backend):
            out[backend] = [sht.alm2map(a[0], nside, lmax = lmax), sht.alm2map(a, nside, lmax = lmax),
                            sht.alm2map(a, nside, lmax = lmax, pol = False), sht.alm2map(a, nside, lmax = lmax, pixwin = True),
                            sht.alm2map_der1(a[0], nside, lmax = lmax)]
            out[backend] += [sht.alm2map_spin(a[:2], nside, s, lmax = lmax) for s in range(1, 6)]
    for new, ref in zip(out['ducc0'], out['healpy']):
        _close(new, ref)


@needs_ducc
def test_ducc0_spectra_and_smoothing_match_healpy():
    m = _maps(64, 3, seed = 5)
    out = {}
    for backend in ['healpy', 'ducc0']:
        with sht.use_backend(backend):
            out[backend] = [sht.anafast(m[0]), sht.anafast(m[0], m[1]), sht.anafast(m),
                            sht.smoothing(m[0], fwhm = np.radians(2.)), sht.smoothing(m, fwhm = np.radians(2.))]
    for new, ref in zip(out['ducc0'], out['healpy']):
        _close(new, ref)
