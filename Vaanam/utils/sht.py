r"""
Spherical-harmonic transforms on HEALPix maps, with a choice of backend.

All transforms in Vaanam go through this module. Two backends are supported:

* ``'healpy'`` : the transforms of :mod:`healpy` (always available).
* ``'ducc0'``  : the transforms of `ducc0 <https://gitlab.mpcdf.mpg.de/mtr/ducc>`_,
  which are 1.5 to 4 times faster for maps with ``NSIDE >= 512``. ``ducc0`` is an optional
  dependency (``pip install ducc0``).

``ducc0`` is used when it is installed, and ``healpy`` otherwise. The two give the
same results to floating-point precision, including the harmonic analysis, which
always uses ``iter = 0`` with HEALPix pixel weights. The backend can be changed
globally with :func:`set_backend`, or for a block of code with :func:`use_backend`:

.. code-block:: python

    from Vaanam.utils import sht

    with sht.use_backend('healpy'):
        out = RT.process(shells)     #every transform inside runs on healpy

Maps are in RING ordering and harmonic coefficients in healpy ordering for both
backends, so outputs of the two can be mixed freely.
"""

import os, contextlib
import numpy as np
import healpy as hp
import numba as nb

try:
    import ducc0
except ImportError:
    ducc0 = None

__all__ = ['map2alm', 'alm2map', 'alm2map_spin', 'alm2map_der1', 'anafast', 'smoothing',
           'get_backend', 'set_backend', 'use_backend', 'available_backends', 'get_nthreads', 'set_nthreads']

_BACKENDS = ('healpy', 'ducc0')
_STATE    = {'backend' : 'ducc0' if ducc0 is not None else 'healpy', 'nthreads' : None}


def available_backends():
    r"""Backends that can be used in this environment."""
    return ('healpy', 'ducc0') if ducc0 is not None else ('healpy',)


def get_backend():
    r"""Name of the backend currently used for transforms."""
    return _STATE['backend']


def set_backend(name):
    r"""
    Set the backend used for all transforms.

    Parameters
    ----------
    name : {'healpy', 'ducc0', 'auto'}
        ``'auto'`` selects ``ducc0`` if it is installed and ``healpy`` otherwise.
    """
    if name == 'auto': name = 'ducc0' if ducc0 is not None else 'healpy'
    if name not in _BACKENDS: raise ValueError(f"Unknown backend {name}. Use one of {_BACKENDS + ('auto',)}")
    if name == 'ducc0' and ducc0 is None: raise ImportError("The ducc0 backend needs the ducc0 package (pip install ducc0)")
    _STATE['backend'] = name


@contextlib.contextmanager
def use_backend(name):
    r"""
    Context manager that runs the enclosed code with the given backend.

    Calls into Vaanam's routines inside the block use this backend, including
    those that run their transforms in parallel worker processes.
    """
    old = _STATE['backend']
    set_backend(name)
    try:
        yield
    finally:
        _STATE['backend'] = old


def get_nthreads():
    r"""
    Threads used by the ``ducc0`` backend. Unless set with :func:`set_nthreads`, this
    is ``OMP_NUM_THREADS`` if defined, and otherwise the number of CPUs available
    to this process. (``healpy`` follows ``OMP_NUM_THREADS`` itself.)
    """
    if _STATE['nthreads'] is not None: return _STATE['nthreads']
    if os.environ.get('OMP_NUM_THREADS', '').isdigit(): return max(int(os.environ['OMP_NUM_THREADS']), 1)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def set_nthreads(n = None):
    r"""Set the threads used by the ``ducc0`` backend (``None`` restores the default)."""
    _STATE['nthreads'] = None if n is None else int(n)


#----------------------------------------------------------------------------------------
# ducc0 helpers
#----------------------------------------------------------------------------------------

_GEOM = {}
def _geometry(nside):
    if nside not in _GEOM: _GEOM[nside] = ducc0.healpix.Healpix_Base(nside, 'RING').sht_info()
    return _GEOM[nside]


_WGT = {}
def _pixel_weights(nside):
    r"""
    The compressed HEALPix pixel weights, from the same file (and download cache) that
    :func:`healpy.map2alm` uses with ``use_pixel_weights = True``.
    """
    if nside not in _WGT:
        from astropy.io import fits
        from astropy.utils import data
        fname = 'full_weights/healpix_full_weights_nside_%04d.fits' % nside
        with data.conf.set_temp('dataurl', hp.sphtfunc.DATAURL), data.conf.set_temp('dataurl_mirror', hp.sphtfunc.DATAURL_MIRROR), \
             data.conf.set_temp('remote_timeout', 30):
            path = data.get_pkg_data_filename(fname, package = 'healpy')
        wgt  = np.ascontiguousarray(fits.getdata(path).field(0), dtype = np.float64).ravel()
        _WGT[nside] = (wgt,) + _ring_offsets(nside)
    return _WGT[nside]


def _ring_offsets(nside):
    r"""First pixel of each northern ring, and first entry of its weights in the compressed weight array."""
    i      = np.arange(2 * nside)
    qpix   = np.minimum(nside, i + 1)
    shift  = (i < nside - 1) | ((i + nside) % 2 == 1)
    wpix   = (qpix + 1) // 2 + ((qpix % 2 == 0) & ~shift)
    pstart = np.concatenate([[0], np.cumsum(4 * qpix)[:-1]]).astype(np.int64)
    vstart = np.concatenate([[0], np.cumsum(wpix)[:-1]]).astype(np.int64)
    return pstart, vstart


@nb.njit(parallel = True, cache = True)
def _weight_map(m, wgt, nside, pstart, vstart, norm, out):
    r"""
    ``out = norm * (1 + w_p) * m`` for the compressed pixel weights ``wgt``, with UNSEEN
    pixels of ``m`` set to zero as in healpy. The weights are shared by pixels related
    by the symmetries of each ring, and between the two hemispheres; this follows
    ``apply_fullweights`` of Healpix C++.
    """
    npix = m.size
    bad  = -1.6375e30                         #healpy.UNSEEN, masked with healpy.mask_bad's tolerance
    tol  = 1e-8 + 1e-5 * 1.6375e30
    for i in nb.prange(2 * nside):
        shifted = (i < nside - 1) or ((i + nside) % 2 == 1)
        qpix    = min(nside, i + 1)
        p0, v0  = pstart[i], vstart[i]
        psouth  = npix - p0 - 4 * qpix
        for j in range(4 * qpix):
            j4   = j % qpix
            rpix = min(j4, qpix - (1 if shifted else 0) - j4)
            f    = norm * (1. + wgt[v0 + rpix])
            x    = m[p0 + j]
            out[p0 + j] = 0. if abs(x - bad) <= tol else f * x
            if i != 2 * nside - 1:
                x = m[psouth + j]
                out[psouth + j] = 0. if abs(x - bad) <= tol else f * x


def _ducc_map2alm(maps, nside, lmax, spin):
    r"""Pixel-weighted harmonic analysis of ``maps`` (shape ``(ncomp, npix)``) with ducc0."""
    wgt, pstart, vstart = _pixel_weights(nside)
    norm = 4 * np.pi / maps.shape[1]
    weighted = np.empty(maps.shape, dtype = np.float64)
    for c in range(maps.shape[0]): _weight_map(np.ascontiguousarray(maps[c]), wgt, nside, pstart, vstart, norm, weighted[c])
    return ducc0.sht.adjoint_synthesis(map = weighted, lmax = lmax, spin = spin, nthreads = get_nthreads(), **_geometry(nside))


def _ducc_synthesis(alms, nside, lmax, spin):
    r"""Synthesis of ``alms`` (shape ``(ncomp, nalm)``) with ducc0."""
    alms = np.ascontiguousarray(alms, dtype = np.complex128)
    return ducc0.sht.synthesis(alm = alms, lmax = lmax, spin = spin, nthreads = get_nthreads(), **_geometry(nside))


def _as_maps(maps):
    r"""Maps as an array of shape ``(ncomp, npix)``, without copying; masked pixels of masked arrays become UNSEEN."""
    m = np.asarray(hp.pixelfunc.ma_to_array(maps))
    return m[None] if m.ndim == 1 else m


def _lmax_of(alms, lmax):
    return hp.Alm.getlmax(np.shape(alms)[-1]) if lmax is None else lmax


#----------------------------------------------------------------------------------------
# Transforms
#----------------------------------------------------------------------------------------

def map2alm(maps, lmax = None, pol = True):
    r"""
    Harmonic analysis with HEALPix pixel weights and no iterations.

    Equivalent to ``healpy.map2alm(maps, lmax, pol = pol, iter = 0,
    use_pixel_weights = True)``. Pixel weights exist for ``NSIDE >= 32``.

    Parameters
    ----------
    maps : array_like
        One map, or several maps with shape ``(n, n_pix)``.
    lmax : int, optional
        Maximum multipole. Defaults to ``3 * NSIDE - 1``.
    pol : bool, optional
        If ``True`` and three maps are given, they are treated as :math:`(T, Q,
        U)` and the output is :math:`(T, E, B)`. Otherwise each map is analysed
        as a scalar.

    Returns
    -------
    alms : numpy.ndarray
        Harmonic coefficients, with shape ``(n_alm,)`` for one map and ``(n,
        n_alm)`` otherwise.
    """
    single = np.ndim(maps) == 1
    nside  = hp.npix2nside(np.shape(maps)[-1])
    lmax   = 3 * nside - 1 if lmax is None else lmax
    if nside < 32: raise ValueError(f"HEALPix pixel weights are only available for NSIDE >= 32, not {nside}")

    if get_backend() == 'healpy':
        alms = hp.map2alm(maps, lmax = lmax, pol = pol, iter = 0, use_pixel_weights = True)
        return np.asarray(alms)

    m = _as_maps(maps)
    if pol and len(m) == 3:
        T  = _ducc_map2alm(m[:1], nside, lmax, 0)
        EB = _ducc_map2alm(m[1:], nside, lmax, 2)
        return np.concatenate([T, EB])
    alms = np.concatenate([_ducc_map2alm(m[c:c + 1], nside, lmax, 0) for c in range(len(m))])
    return alms[0] if single else alms


def alm2map(alms, nside, lmax = None, pol = True, pixwin = False):
    r"""
    Synthesis of HEALPix maps, as :func:`healpy.alm2map`.

    Parameters
    ----------
    alms : array_like
        One set of coefficients, or several with shape ``(n, n_alm)``.
    nside : int
        Resolution of the output maps.
    lmax : int, optional
        Maximum multipole of ``alms``. Inferred from their size if not given.
    pol : bool, optional
        If ``True`` and three sets are given, they are treated as :math:`(T, E,
        B)` and the output is :math:`(T, Q, U)`.
    pixwin : bool, optional
        Multiply by the HEALPix pixel window function.

    Returns
    -------
    maps : numpy.ndarray
        Maps with shape ``(n_pix,)`` for one set of coefficients and ``(n,
        n_pix)`` otherwise.
    """
    single = np.ndim(alms) == 1
    lmax   = _lmax_of(alms, lmax)

    if get_backend() == 'healpy':
        return np.asarray(hp.alm2map(alms, nside, lmax = lmax, pol = pol, pixwin = pixwin, verbose = False))

    a = np.array(alms, dtype = np.complex128, ndmin = 2, copy = pixwin)
    polar = pol and len(a) == 3
    if pixwin:
        pw = hp.pixwin(nside, pol = True, lmax = lmax)
        for c in range(len(a)): hp.almxfl(a[c], pw[1] if (polar and c > 0) else pw[0], inplace = True)
    if polar:
        return np.concatenate([_ducc_synthesis(a[:1], nside, lmax, 0), _ducc_synthesis(a[1:], nside, lmax, 2)])
    maps = np.concatenate([_ducc_synthesis(a[c:c + 1], nside, lmax, 0) for c in range(len(a))])
    return maps[0] if single else maps


def alm2map_spin(alms, nside, spin, lmax = None):
    r"""
    Synthesis of a spin-weighted field, as :func:`healpy.alm2map_spin`.

    Parameters
    ----------
    alms : array_like
        Gradient and curl coefficients, shape ``(2, n_alm)``.
    nside : int
        Resolution of the output maps.
    spin : int
        Spin weight, ``>= 1``.
    lmax : int, optional
        Maximum multipole of ``alms``.

    Returns
    -------
    maps : numpy.ndarray
        Real and imaginary parts of the field, shape ``(2, n_pix)``.
    """
    lmax = _lmax_of(alms, lmax)
    if get_backend() == 'healpy':
        return np.asarray(hp.alm2map_spin(list(alms), nside, spin, lmax))
    return _ducc_synthesis(alms, nside, lmax, spin)


def alm2map_der1(alm, nside, lmax = None):
    r"""
    A scalar map and its first derivatives, as :func:`healpy.alm2map_der1`.

    Returns
    -------
    maps : numpy.ndarray
        The map, :math:`\partial_\theta` and :math:`\partial_\phi/\sin\theta`
        of it, shape ``(3, n_pix)``.
    """
    lmax = _lmax_of(alm, lmax)
    if get_backend() == 'healpy':
        return np.asarray(hp.alm2map_der1(alm, nside, lmax = lmax))
    ell  = hp.Alm.getlm(lmax)[0]
    grad = np.sqrt(ell * (ell + 1.)) * alm
    return np.concatenate([_ducc_synthesis(np.atleast_2d(alm), nside, lmax, 0),
                           _ducc_synthesis(np.array([grad, np.zeros_like(grad)]), nside, lmax, 1)])


def anafast(map1, map2 = None, lmax = None, pol = True):
    r"""
    Auto- or cross-power spectra of maps, as :func:`healpy.anafast` with
    ``iter = 0`` and pixel weights.

    Returns
    -------
    cl : numpy.ndarray
        One spectrum, or for :math:`(T, Q, U)` maps with ``pol = True`` the six
        spectra TT, EE, BB, TE, EB, TB.
    """
    a1 = map2alm(map1, lmax = lmax, pol = pol)
    a2 = a1 if map2 is None else map2alm(map2, lmax = lmax, pol = pol)
    return np.asarray(hp.alm2cl(a1, a2))


def smoothing(map_in, fwhm = 0.0, beam_window = None, lmax = None, pol = True):
    r"""
    Smooth maps with a Gaussian beam (``fwhm``, in radians) or a given beam window
    function, as :func:`healpy.smoothing` with ``iter = 0`` and pixel weights.
    """
    nside = hp.npix2nside(np.shape(map_in)[-1])
    lmax  = 3 * nside - 1 if lmax is None else lmax
    alms  = map2alm(map_in, lmax = lmax, pol = pol)
    hp.smoothalm(alms, fwhm = fwhm, beam_window = beam_window, pol = pol, inplace = True, verbose = False)
    return alm2map(alms, nside, lmax = lmax, pol = pol)


#Compile the pixel-weight kernel now, so the first transform does not pay for it
_weight_map(np.zeros(48), np.zeros(8), 2, *_ring_offsets(2), 1., np.zeros(48))
