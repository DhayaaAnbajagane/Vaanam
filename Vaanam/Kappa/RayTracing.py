"""
Full-sky multi-plane ray tracing through density shells.

:class:`MakeRayTracedShells` implements the backward ray-tracing scheme of Broxterman et al.
(2024). The module also contains the spherical-geometry helpers it uses, such as
:func:`move_on_sphere` and :func:`derivative_maps`.
"""

import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
from astropy import units as u
import itertools, os
import numba as nb

from ..utils import BaseMemmapParallel, sht
from .Kappa import kappa_prefactor
from . import _raytrace_kernels as K

__all__ = ['MakeRayTracedShells', 'shell_redshifts', 'move_on_sphere', 'derivative_maps']

#Columns of the per-ray state array
_POS   = slice(0, 3)   #unit vector of the ray position on the current plane
_D     = slice(3, 5)   #beta^n - beta^{n-1}, in the local (theta, phi) basis at beta^n
_APREV = slice(5, 9)   #A^{n-1} (row-major), output index in the local basis at beta^n
_ACURR = slice(9, 13)  #A^{n}   (row-major), output index in the local basis at beta^n
_ROT   = 13            #accumulated parallel-transport angle of the observer frame
_NSTATE = 14

_OUTPUTS = ('kappa', 'gamma1', 'gamma2', 'omega', 'beta', 'rotation')


def shell_redshifts(z_bin_edges, comoving_edges, reverse_interp, z_shell):
    r"""
    Redshift assigned to each shell when weighting it in the lensing kernel.

    Parameters
    ----------
    z_bin_edges : numpy.ndarray
        Redshift edges of the shells.
    comoving_edges : numpy.ndarray
        Comoving distances of the edges, in Mpc.
    reverse_interp : callable
        Interpolator from comoving distance to redshift.
    z_shell : {'inner', 'center'} or array_like
        ``'inner'`` uses the inner edge, as in :class:`MakeKappaShells`, which
        matches lightcones written at the time a particle crosses the inner
        boundary. ``'center'`` uses the redshift at the comoving centre, which
        is appropriate for shells generated from theory spectra (e.g. by
        :class:`ConditionalLognormalShells`). An array gives one redshift per
        shell, so the two conventions can be mixed.

    Returns
    -------
    z : numpy.ndarray
        One redshift per shell.
    """

    if isinstance(z_shell, str):
        if z_shell == 'inner':
            return np.asarray(z_bin_edges[:-1], dtype = np.float64)
        elif z_shell == 'center':
            return reverse_interp(0.5 * (comoving_edges[1:] + comoving_edges[:-1]))
        raise ValueError(f"Unknown z_shell {z_shell}. Use 'inner', 'center' or an array")

    z_shell = np.asarray(z_shell, dtype = np.float64)
    assert z_shell.size == len(z_bin_edges) - 1, "z_shell must have one entry per shell"

    return z_shell


def _local_frame(pos):
    r"""
    Orthonormal tangent basis :math:`(\hat{e}_\theta, \hat{e}_\phi)` at unit vectors ``pos``.
    """

    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    rho     = np.sqrt(x * x + y * y)
    cphi, sphi = x / rho, y / rho

    e_t = np.stack([z * cphi, z * sphi, -rho], axis = 1)
    e_p = np.stack([-sphi, cphi, np.zeros_like(x)], axis = 1)

    return e_t, e_p


def move_on_sphere(pos, d, e_t = None, e_p = None):
    r"""
    Displace points along great circles and parallel transport their frames.

    Each point moves by the tangent vector :math:`\mathbf{d} = d_\theta
    \hat{e}_\theta + d_\phi \hat{e}_\phi` (in radians) along the great
    circle it defines. The angle :math:`\rho` returned is that of the
    parallel-transported :math:`\hat{e}_\theta` in the local basis at the
    new position, :math:`\hat{e}_\theta' = \cos\rho\,\hat{e}_\theta +
    \sin\rho\,\hat{e}_\phi`. Components of transported vectors in the new
    local basis follow from a rotation by :math:`\rho`.

    Parameters
    ----------
    pos : numpy.ndarray
        Unit vectors of shape ``(n, 3)``.
    d : numpy.ndarray
        Displacements with shape ``(n, 2)`` in the local basis at ``pos``.
    e_t, e_p : numpy.ndarray, optional
        Local basis at ``pos``, if already available.

    Returns
    -------
    pos_new : numpy.ndarray
        Displaced unit vectors.
    rho : numpy.ndarray
        Parallel-transport angles.
    """

    if e_t is None: e_t, e_p = _local_frame(pos)

    dvec  = d[:, 0:1] * e_t + d[:, 1:2] * e_p
    s     = np.sqrt(np.sum(dvec * dvec, 1))
    moved = s > 0
    t     = np.zeros_like(dvec)
    t[moved] = dvec[moved] / s[moved, None]

    cs, ss  = np.cos(s)[:, None], np.sin(s)[:, None]
    pos_new = cs * pos + ss * t
    pos_new /= np.sqrt(np.sum(pos_new * pos_new, 1))[:, None]
    t_new   = -ss * pos + cs * t
    nvec    = np.cross(pos, t)

    #Transported e_theta: tangent part rotates with the geodesic, normal part is unchanged
    e_t_trans = np.sum(e_t * t, 1)[:, None] * t_new + np.sum(e_t * nvec, 1)[:, None] * nvec
    e_t_trans[~moved] = e_t[~moved]

    e_t_new, e_p_new = _local_frame(pos_new)
    rho = np.arctan2(np.sum(e_t_trans * e_p_new, 1), np.sum(e_t_trans * e_t_new, 1))

    return pos_new, rho


def _rotate(R_c, R_s, M):
    r"""
    Apply the 2D rotation :math:`R(\rho) = [[c, -s], [s, c]]` to the output
    (row) index of row-major 2x2 matrices ``M`` with shape ``(n, 4)``.
    """

    out = np.empty_like(M)
    out[:, 0] = R_c * M[:, 0] - R_s * M[:, 2]
    out[:, 1] = R_c * M[:, 1] - R_s * M[:, 3]
    out[:, 2] = R_s * M[:, 0] + R_c * M[:, 2]
    out[:, 3] = R_s * M[:, 1] + R_c * M[:, 3]

    return out


def _spin_factor(ell, s):
    r""":math:`\sqrt{(\ell+s)!/(\ell-s)!}`, zero for :math:`\ell < s`."""
    out = np.ones_like(ell)
    for k in range(-s + 1, s + 1): out = out * (ell + k)
    return np.sqrt(np.clip(out, 0, None))


def _contract_weights(rank, nconj):
    r"""Weights :math:`w_k` with :math:`T(m, \ldots, \bar{m}, \ldots) = \sum_k w_k T_k`, :math:`m = (1, i)`."""
    w = np.zeros(rank + 1, dtype = np.complex128)
    for idx in itertools.product([0, 1], repeat = rank):
        val = 1
        for n, a in enumerate(idx):
            val *= 1 if a == 0 else (-1j if n >= rank - nconj else 1j)
        w[sum(idx)] += val
    return w


def derivative_maps(psi_lm, nside, lmax, rank, out = None, row = 0):
    r"""
    Symmetrised covariant derivatives of a scalar field on HEALPix pixels.

    The rank-:math:`r` derivative :math:`\nabla^r\psi` is a symmetric
    tensor; its components in the local :math:`(\hat{\theta},
    \hat{\phi})` basis are returned ordered by the number :math:`k` of
    :math:`\phi` indices. They are obtained exactly from spin-weighted
    transforms of :math:`\psi_{\ell m}`: contracting with :math:`m =
    \hat{\theta} + i\hat{\phi}` and :math:`\bar{m}` gives spin-:math:`s`
    fields

    .. math::

        \nabla^r\psi(m^{r - j}, \bar{m}^{j}) = (-1)^{s+1}\,{}_{s}\mathcal{Y}\left[
        \sqrt{\tfrac{(\ell+s)!}{(\ell-s)!}}\, P_{r,j}(\ell)\,\psi_{\ell m}\right],
        \qquad s = r - 2j,

    where :math:`P_{r,j}` are polynomials in :math:`\nabla^2 = -\ell(\ell+1)`
    that include the curvature terms of the unit sphere: :math:`1` for
    :math:`j = 0`, :math:`\nabla^2` (rank 2), :math:`\nabla^2 + 2/3`
    (rank 3), :math:`\nabla^2 + 2` and :math:`\nabla^4 + \tfrac{2}{3}
    \nabla^2` (rank 4), and :math:`\nabla^2 + 4` and :math:`\nabla^4 +
    2\nabla^2 + \tfrac{8}{5}` (rank 5). The sign is :math:`+1` for spin 0. These were fixed
    against direct derivatives in geodesic normal coordinates.

    Parameters
    ----------
    psi_lm : numpy.ndarray
        Harmonic coefficients of the field, in healpy ordering.
    nside : int
        HEALPix resolution of the output maps.
    lmax : int
        Maximum multipole of ``psi_lm``.
    rank : {1, 2, 3, 4, 5}
        Order of the derivative.
    out : numpy.ndarray, optional
        Array of shape ``(n, n_pix)`` to write the components into, at rows
        ``row`` to ``row + rank``.
    row : int, optional
        First row of ``out`` to write.

    Returns
    -------
    T : numpy.ndarray
        Components with shape ``(rank + 1, n_pix)``, or ``out`` if given.
    """

    #Coefficients (c0, c1, c2) of the polynomials c0 + c1 lap + c2 lap^2
    polys = {1: [(1., 0., 0.)], 2: [(1., 0., 0.), (0., 1., 0.)], 3: [(1., 0., 0.), (2. / 3., 1., 0.)],
             4: [(1., 0., 0.), (2., 1., 0.), (0., 2. / 3., 1.)], 5: [(1., 0., 0.), (4., 1., 0.), (8. / 5., 2., 1.)]}[rank]
    psi_lm = np.ascontiguousarray(psi_lm, dtype = np.complex128)
    alms   = [K.spin_alm(psi_lm, lmax, rank - 2 * j, *c) for j, c in enumerate(polys)]
    zero   = np.zeros_like(psi_lm)

    #Real and imaginary parts of the contractions, in the order of _inversion(rank)
    if rank == 1:
        re, im = sht.alm2map_spin([alms[0], zero], nside, 1, lmax)
        vals = [re, im]
    elif rank == 2:
        S0, re, im = sht.alm2map([alms[1], alms[0], zero], nside, lmax = lmax, pol = True)   #spin 0 and spin 2 in one transform
        vals = [-re, -im, S0]
    elif rank == 3:
        re3, im3 = sht.alm2map_spin([alms[0], zero], nside, 3, lmax)
        re1, im1 = sht.alm2map_spin([alms[1], zero], nside, 1, lmax)
        vals = [re3, im3, re1, im1]
    elif rank == 4:
        re4, im4 = sht.alm2map_spin([alms[0], zero], nside, 4, lmax)
        S0, re2, im2 = sht.alm2map([alms[2], alms[1], zero], nside, lmax = lmax, pol = True)
        vals = [-re4, -im4, -re2, -im2, S0]
    else:
        re5, im5 = sht.alm2map_spin([alms[0], zero], nside, 5, lmax)
        re3, im3 = sht.alm2map_spin([alms[1], zero], nside, 3, lmax)
        re1, im1 = sht.alm2map_spin([alms[2], zero], nside, 1, lmax)
        vals = [re5, im5, re3, im3, re1, im1]

    if out is None:
        out, row = np.empty((rank + 1, hp.nside2npix(nside))), 0
    K.combine(_inversion(rank), tuple(np.ascontiguousarray(v, dtype = np.float64) for v in vals), out, row)

    return out


_INV = {}
def _inversion(rank):
    r"""Matrix taking the real and imaginary parts of the contractions to the tensor components."""
    if rank not in _INV:
        rows = []
        for nconj in range(rank // 2 + 1):
            w = _contract_weights(rank, nconj)
            rows += [w.real] if rank == 2 * nconj else [w.real, w.imag]
        _INV[rank] = np.linalg.inv(np.array(rows))
    return _INV[rank]


_INTERP = {'ngp' : 0, 'bilinear' : 1, 'taylor' : 2}


class MakeRayTracedShells(BaseMemmapParallel):
    r"""
    Full-sky multi-plane ray tracing through density shells.

    Implements the backward ray-tracing scheme of Section 2 of Broxterman
    et al. (2024), following Hilbert et al. (2009) and Becker (2013). Rays
    start at the centres of a HEALPix grid at the observer and are deflected
    at each lens plane (the comoving centre of each density shell). The
    angular positions and distortion matrices obey the two-plane recurrences

    .. math::

        \boldsymbol{\beta}^{n+1} = (1 - f_n)\,\boldsymbol{\beta}^{n-1}
        + f_n\,\boldsymbol{\beta}^{n} - g_n\,\boldsymbol{\alpha}^{n},
        \qquad
        A^{n+1} = (1 - f_n)\,A^{n-1} + f_n\,A^{n} - g_n\,U^{n}A^{n},

    with :math:`f_n = \frac{\chi^n}{\chi^{n+1}}\frac{\chi^{n+1} -
    \chi^{n-1}}{\chi^n - \chi^{n-1}}` and :math:`g_n = (\chi^{n+1} -
    \chi^n)/\chi^{n+1}`. The deflection :math:`\boldsymbol{\alpha} = \nabla
    \psi` and shear matrix :math:`U_{ij} = \nabla_i\nabla_j\psi` are the
    covariant derivatives of the lensing potential of each plane, obtained in
    harmonic space from

    .. math::

        \psi^n_{\ell m} = \frac{-2 K^n_{\ell m}}{\ell(\ell + 1)}, \qquad
        K^n = \frac{3\Omega_{\rm m}H_0^2}{2c^2}\,\chi^n (1 + z^n)\,
        \Delta\chi^n\,\delta^n.

    By default they are evaluated at each ray with a Taylor expansion about
    the nearest pixel of the lens maps, using exact higher derivatives of
    :math:`\psi` from spin-weighted transforms (see :func:`derivative_maps`).
    Unlike bilinear interpolation, this does not smooth the lensing field.
    The ray displacement and distortion matrix are parallel transported to
    the local :math:`(\hat{\theta}, \hat{\phi})` basis whenever a ray moves,
    and lens-map values are projected onto the basis at the ray, which avoids
    the coordinate singularity at the poles. The per-ray work runs in
    parallel numba kernels.

    Sources are placed at the outer edge of the requested shells, and at any
    additional redshifts (e.g. :math:`z_* \approx 1100` for CMB lensing).
    Planes without matter between lens planes are exactly accounted for by
    the recurrence, so arbitrary source distances can be added.

    Parameters
    ----------
    OmegaM, h, w0, wa : float
        Cosmological parameters, as in :class:`MakeKappaShells`.
    z_bin_edges : array_like
        Redshift edges of the density shells.
    NSIDE : int
        HEALPix resolution of the ray grid, and of the outputs.
    lmax : int, optional
        Maximum multipole of the lensing potential. Defaults to
        ``3 * nside - 1`` of the density shells.
    nside_maps : int, optional
        HEALPix resolution of the lens maps. Defaults to ``NSIDE``, so that
        rays start at the centres of the map pixels.
    interp : {'taylor', 'bilinear', 'ngp'}, optional
        Evaluation of the lens maps at the rays. ``'taylor'`` expands about
        the nearest map pixel to order ``interp_order`` and has no smoothing.
        For rays a full pixel away from a pixel centre and ``nside_maps =
        NSIDE``, the convergence transfer is within 0.1 per cent of unity up
        to :math:`\ell = N_{\rm side}` and 0.5 per cent at :math:`2N_{\rm
        side}` with ``interp_order = 3``; order 2 is about 25 per cent faster
        and within 0.5 per cent up to :math:`N_{\rm side}`, rising to 2 per
        cent at :math:`2N_{\rm side}`.
        ``'bilinear'`` (as in Broxterman et al. 2024) averages the 4
        neighbouring pixels, which smooths the field by an amount that
        depends on :math:`\ell/N_{\rm side}` of the lens maps (about 1.5, 6
        and 22 per cent in power at :math:`\ell/N_{\rm side} = 1/4, 1/2` and
        1). ``'ngp'`` uses the nearest pixel value.
    interp_order : {0, 1, 2, 3}, optional
        Order of the Taylor expansion of the shear matrix; the deflection is
        expanded to one order higher. Order ``n`` needs derivatives of
        :math:`\psi` up to order ``n + 2``: 14 lens maps per plane for order
        2 and 20 for order 3. Order 1 overestimates the small-scale power and
        is not recommended.
    source_shells : 'all', None or array_like, optional
        Indices of the shells whose outer edges are source planes.
    z_sources : array_like, optional
        Additional source redshifts, e.g. ``[1100]``.
    outputs : sequence of str, optional
        Any of ``'kappa'``, ``'gamma1'``, ``'gamma2'``, ``'omega'``,
        ``'beta'`` (deflected angular positions) and ``'rotation'`` (the
        parallel-transport angle of the observer frame at the source, needed
        to lens polarization).
    z_shell : {'inner', 'center'} or array_like, optional
        Redshift used for the :math:`(1+z)` factor of each lens plane. See
        :func:`shell_redshifts`.
    map_dtype : numpy dtype, optional
        Precision of the lens maps. The ray state is always double precision.
    in_memory : bool, optional
        Keep the ray state (14 doubles per ray) in memory. If ``False`` it is
        memory mapped from a file in ``tmp_path``.
    n_jobs : int, optional
        Number of threads of the numba kernels.
    tmp_path : str, optional
        Directory of the memory-mapped ray state when ``in_memory = False``.
    max_nbytes, verbose
        Accepted for consistency with the other :class:`BaseMemmapParallel`
        classes; the ray tracing does not use joblib.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, NSIDE, lmax = None, nside_maps = None, interp = 'taylor', interp_order = 3,
                 source_shells = 'all', z_sources = None, outputs = ('kappa',), z_shell = 'inner', map_dtype = np.float32,
                 in_memory = True, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

        for o in outputs: assert o in _OUTPUTS, f"Unknown output {o}. Choose from {_OUTPUTS}"
        assert interp in _INTERP, f"Unknown interpolation {interp}. Choose from {tuple(_INTERP)}"
        assert interp_order in (0, 1, 2, 3), "interp_order must be 0, 1, 2 or 3"

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = np.asarray(z_bin_edges, dtype = np.float64)
        self.NSIDE          = NSIDE
        self.lmax           = lmax
        self.nside_maps     = NSIDE if nside_maps is None else nside_maps
        self.interp         = interp
        self.interp_order   = interp_order
        self.outputs        = tuple(outputs)
        self.map_dtype      = map_dtype
        self.in_memory      = in_memory

        z_sources  = np.atleast_1d(z_sources if z_sources is not None else []).astype(np.float64)
        z_max      = max(np.max(self.z_bin_edges), np.max(z_sources) if z_sources.size else 0)
        z          = np.expm1(np.linspace(0, np.log1p(z_max), 5000)) #uniform in ln(1 + z), keeps chi(z) strictly increasing
        d          = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp = interpolate.CubicSpline(d, z)

        self.comoving_edges  = self.cosmo_fiducial.comoving_distance(self.z_bin_edges).value
        self.comoving_center = 0.5 * (self.comoving_edges[1:] + self.comoving_edges[:-1])
        self.dchi            = np.diff(self.comoving_edges)
        self.z_plane         = shell_redshifts(self.z_bin_edges, self.comoving_edges, reverse_interp, z_shell)

        self.kappa_pref_evaluated = kappa_prefactor(self.cosmo_fiducial.H0, self.cosmo_fiducial.Om0, length_unit = 'Mpc')

        n_shells = self.z_bin_edges.size - 1
        if isinstance(source_shells, str) and source_shells == 'all':
            source_shells = np.arange(n_shells)
        source_shells = np.atleast_1d(source_shells if source_shells is not None else []).astype(int)

        #Source planes: outer shell edges, then the extra redshifts
        z_src   = np.concatenate([self.z_bin_edges[source_shells + 1], z_sources])
        chi_ext = self.cosmo_fiducial.comoving_distance(z_sources).value if z_sources.size else np.zeros(0)
        chi_src = np.concatenate([self.comoving_edges[source_shells + 1], chi_ext])
        order   = np.argsort(chi_src)

        self.z_source   = z_src[order]
        self.chi_source = chi_src[order]

        assert np.all(np.diff(self.chi_source) > 0), "Source planes must be at distinct distances"
        assert not np.any(np.isin(self.chi_source, self.comoving_center)), "Source planes cannot coincide with lens planes"
        assert np.all(self.chi_source > 0), "Source planes must be behind the observer"

        #Events ordered by distance: ('lens', shell index) or ('source', output index)
        events = [(c, 'lens', i) for i, c in enumerate(self.comoving_center)]
        events = events + [(c, 'source', i) for i, c in enumerate(self.chi_source)]
        events = sorted(events, key = lambda e: e[0])

        #Lens planes beyond the farthest source do nothing to the outputs
        last = max([n for n, e in enumerate(events) if e[1] == 'source'], default = -1)
        self.events = events[:last + 1]


    @property
    def max_rank(self):
        r"""Highest derivative of the lensing potential needed by the interpolation."""
        return 2 + self.interp_order if self.interp == 'taylor' else 2


    def plane_maps(self, density, index):
        r"""
        Derivative maps of the lensing potential of one lens plane.

        Parameters
        ----------
        density : array_like
            Overdensity map :math:`\delta` of the shell.
        index : int
            Shell index, used for the lensing weight.

        Returns
        -------
        maps : numpy.ndarray
            Array of shape ``(n_comp, n_pix)`` at resolution ``nside_maps``
            holding :math:`\nabla\psi, \nabla^2\psi, \ldots` up to
            :attr:`max_rank`, in the local basis of each pixel (see
            :func:`derivative_maps`).
        """

        nside_in = hp.npix2nside(len(density))
        lmax     = 3 * nside_in - 1 if self.lmax is None else self.lmax

        pref   = self.kappa_pref_evaluated * self.comoving_center[index] * (1 + self.z_plane[index]) * self.dchi[index]
        K_lm   = sht.map2alm(pref * np.asarray(density, dtype = np.float64), lmax = lmax)
        ell    = hp.Alm.getlm(lmax)[0]
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            psi_lm = np.where(ell > 0, -2 * K_lm / (ell * (ell + 1.)), 0)
        K_mean = K_lm[0].real / np.sqrt(4 * np.pi)
        del K_lm

        maps = np.empty((sum(r + 1 for r in range(1, self.max_rank + 1)), hp.nside2npix(self.nside_maps)), dtype = self.map_dtype)
        row  = 0
        for rank in range(1, self.max_rank + 1):
            derivative_maps(psi_lm, self.nside_maps, lmax, rank, out = maps, row = row)
            row += rank + 1

        #The mean convergence of the plane has no lensing potential on the sphere, but is kept
        #in the trace of U so that the convergence matches the Born sum of the density shells
        maps[2] += K_mean
        maps[4] += K_mean

        return maps


    def _bilinear_lookup(self, S):
        r"""Bilinear neighbours and weights of each ray, and the unit vectors of those pixels."""

        theta, phi = hp.vec2ang(S[:, 0:3])
        pix, w = hp.get_interp_weights(self.nside_maps, theta, phi)
        del theta, phi
        pvec = np.empty(pix.shape + (3,))
        for k in range(pix.shape[0]):
            pvec[k] = np.stack(hp.pix2vec(self.nside_maps, pix[k]), axis = 1)
        return np.ascontiguousarray(pix, dtype = np.int64), np.ascontiguousarray(w, dtype = np.float64), pvec


    def process(self, density_shells):
        r"""
        Ray trace through the density shells.

        Parameters
        ----------
        density_shells : array_like or iterable
            Overdensity maps, ordered as ``z_bin_edges``. Either an array of
            shape ``(n_shells, n_pix)`` or an iterable yielding one map per
            shell (e.g. :meth:`ConditionalLognormalShells.iterate`), so that
            the shells never need to be held in memory together. All maps
            must share the same resolution.

        Returns
        -------
        out : dict
            ``'z_source'`` holds the source redshifts. Each requested output
            has shape ``(n_sources, n_pix)``, except ``'beta'`` which is
            returned as ``'theta'`` and ``'phi'`` arrays (in radians) of the
            deflected positions.
        """

        nb.set_num_threads(min(self.n_jobs, nb.config.NUMBA_NUM_THREADS))

        npix  = hp.nside2npix(self.NSIDE)
        n_src = self.chi_source.size

        if self.in_memory:
            S, state_path = np.empty((npix, _NSTATE)), None
        else:
            state_path = self.tmp_path + '/tmp_raystate_%d.npy' % np.random.randint(2**60)
            S = np.lib.format.open_memmap(state_path, mode = 'w+', dtype = np.float64, shape = (npix, _NSTATE))

        K.init_state(S, np.stack(hp.pix2vec(self.NSIDE, np.arange(npix)), axis = 1))

        names = ['kappa', 'gamma1', 'gamma2', 'omega', 'rotation']
        out   = {o : np.zeros((n_src, npix)) for o in names if o in self.outputs}
        if 'beta' in self.outputs:
            out['theta'], out['phi'] = np.zeros((n_src, npix)), np.zeros((n_src, npix))
        want  = np.array([o in self.outputs for o in names + ['beta']])
        dummy = np.zeros(1)

        no_maps = np.zeros((0, 0), dtype = self.map_dtype)
        no_pix  = np.zeros((1, 1), dtype = np.int64)
        no_w    = np.ones((1, 1))
        no_vec  = np.zeros((1, 1, 3))
        mode    = _INTERP[self.interp]

        shells   = iter(density_shells)
        n_read   = 0
        chi_prev = 0.

        for n, (chi_curr, kind, index) in enumerate(self.events):

            if kind == 'source':
                rows = [out[o][index] if o in out else dummy for o in names + ['theta', 'phi']]
                K.record(S, *rows, want)

            if n + 1 == len(self.events):
                break

            chi_next = self.events[n + 1][0]
            f = chi_curr / chi_next * (chi_next - chi_prev) / (chi_curr - chi_prev)
            g = (chi_next - chi_curr) / chi_next

            if kind == 'lens':
                #Read shells in order. Shells are always consumed, even if they come from an iterator.
                while n_read <= index:
                    density = next(shells); n_read += 1
                maps = self.plane_maps(density, index); del density
                pix, w, pvec = self._bilinear_lookup(S) if self.interp == 'bilinear' else (no_pix, no_w, no_vec)
                K.step(S, maps, self.nside_maps, pix, w, pvec, f, g, mode, self.interp_order)
                del maps, pix, w, pvec
            else:
                K.step(S, no_maps, self.nside_maps, no_pix, no_w, no_vec, f, g, mode, self.interp_order)

            chi_prev = chi_curr

        out['z_source'] = self.z_source

        del S
        if state_path is not None: os.remove(state_path)

        return out
