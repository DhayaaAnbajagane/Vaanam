"""
Angular auto- and cross-spectra of tophat matter shells.

:func:`shell_cls_ccl` computes them with CCL, combining non-Limber linear spectra with a
Limber nonlinear boost, and :func:`banded_cls_from_function` builds the same banded array
from a user-supplied function.
"""

import numpy as np
import joblib
from scipy import special, interpolate
from ._ccl import import_pyccl

__all__ = ['shell_cls_ccl', 'banded_cls_from_function']


def banded_cls_from_function(cl_func, n_shells, n_band, lmax):
    r"""
    Build a banded array of shell spectra from a user-supplied function.

    Parameters
    ----------
    cl_func : callable
        ``cl_func(i, j)`` returning :math:`C_\ell^{ij}` for
        :math:`\ell = 0, \ldots, \ell_{\max}` (at least ``lmax + 1`` entries).
    n_shells : int
        Total number of shells.
    n_band : int
        Largest shell separation ``i - j`` that is stored.
    lmax : int
        Maximum multipole stored.

    Returns
    -------
    cls : numpy.ndarray
        Array of shape ``(n_shells, n_band + 1, lmax + 1)`` with
        ``cls[i, d] = C_ell(i, i - d)``. Entries with ``i - d < 0`` are zero.
    """

    cls = np.zeros((n_shells, n_band + 1, lmax + 1))

    for i in range(n_shells):
        for d in range(min(i, n_band) + 1):
            cls[i, d] = np.asarray(cl_func(i, i - d))[:lmax + 1]

    return cls


def _shell_quadrature(chi_lo, chi_hi, n_q, weight, cosmo, ccl):
    r"""
    Gauss-Legendre nodes for one tophat shell.

    Returns the nodes ``chi``, scale factors ``a``, quadrature weights
    ``dchi`` and the window ``W(chi)`` normalised to unit integral.
    """

    x, w = np.polynomial.legendre.leggauss(n_q)
    chi  = 0.5 * (chi_hi - chi_lo) * x + 0.5 * (chi_hi + chi_lo)
    dchi = 0.5 * (chi_hi - chi_lo) * w
    a    = ccl.scale_factor_of_chi(cosmo, chi)

    if weight == 'volume':
        W = chi**2
    elif weight == 'uniform':
        W = np.ones_like(chi)
    elif weight == 'redshift':
        W = ccl.h_over_h0(cosmo, a) #dz/dchi up to a constant
    else:
        raise ValueError(f"Unknown shell weight {weight}. Use 'volume', 'uniform' or 'redshift'")

    W = W / np.sum(W * dchi)

    return chi, a, dchi, W


def _limber(cosmo, ccl, chi_lo, chi_hi, ell, n_q, weight, pk_func):
    r"""Limber auto-spectrum of one shell, :math:`\int d\chi\, W^2/\chi^2\, P((\ell+1/2)/\chi)`."""

    chi, a, dchi, W = _shell_quadrature(chi_lo, chi_hi, n_q, weight, cosmo, ccl)
    cl = 0

    for q in range(n_q):
        cl = cl + dchi[q] * W[q]**2 / chi[q]**2 * pk_func(cosmo, (ell + 0.5) / chi[q], a[q])

    return cl


def _nonlimber_single_ell(ell, n_band, chi_edges, chi_nodes, wD_nodes, shell_slices, logk_table, logpk_table, 
                          k_extra, n_per_period, k_cap):
    r"""
    Linear, unequal-time non-Limber spectra for one multipole.

    .. math::

        C_\ell^{ij} = \frac{2}{\pi}\int \mathrm{d}k\, k^2 P_{\rm lin}(k, 0)
        I_i(k) I_j(k), \qquad
        I_i(k) = \int \mathrm{d}\chi\, W_i(\chi) D(\chi) j_\ell(k\chi)

    Rows are processed in blocks of ``n_band + 1`` consecutive shells that
    share one wavenumber grid, so each :math:`I_j(k)` is evaluated once per
    block. The grid covers the range where :math:`j_\ell(k\chi)` is
    non-negligible for the block's shells: it is exponentially small for
    :math:`k\chi \ll \ell`, and beyond :math:`k \sim \ell/\chi` the integrand
    decays as the shell windows average over the oscillations. The spacing
    resolves the fastest oscillation of :math:`I_i I_j`, with period
    :math:`2\pi/(\chi_i + \chi_j)`.

    Returns
    -------
    ell : int
        The multipole.
    cl : numpy.ndarray
        Banded spectra of shape ``(n_shells, n_band + 1)``.
    """

    n_shells = len(shell_slices)
    cl       = np.zeros((n_shells, n_band + 1))
    chi_lo   = np.maximum(chi_edges[:-1], 0.5 * chi_edges[1:]) #guard shells starting at the observer
    block    = n_band + 1

    #Wavenumber grid of each block of rows [b0, b1), see the docstring
    grids = []
    for b0 in range(0, n_shells, block):
        b1   = min(b0 + block, n_shells)
        k_lo = 0.5 * ell / chi_edges[b1] if ell > 10 else 0
        k_hi = 1.5 * (ell + 10) / chi_lo[max(b0 - n_band, 0)] + k_extra
        k_hi = k_hi if k_cap is None else min(k_hi, k_cap)
        dk   = 2 * np.pi / (2 * chi_edges[b1]) / n_per_period
        grids.append((b0, b1, np.arange(max(k_lo, dk), k_hi + dk, dk), dk))

    #Tabulate j_ell once per multipole (20 points per radian), shared by all blocks
    dx       = 0.05
    x_max    = max(k[-1] * chi_edges[b1] for b0, b1, k, dk in grids)
    jl_table = special.spherical_jn(ell, np.arange(0, x_max + 2 * dx, dx))

    def jl(x):
        u = x / dx; i0 = u.astype(np.int64); f = u - i0
        return (1 - f) * jl_table[i0] + f * jl_table[i0 + 1]

    for b0, b1, k, dk in grids:

        w_k = np.exp(np.interp(np.log(k), logk_table, logpk_table)) * k**2 * dk
        js  = range(max(b0 - n_band, 0), b1)   #all shells paired with a row of this block

        I = {}
        for j in js:
            sl   = shell_slices[j]
            I[j] = jl(k[:, None] * chi_nodes[None, sl]) @ wD_nodes[sl]

        for i in range(b0, b1):
            for d in range(min(i, n_band) + 1):
                cl[i, d] = (2 / np.pi) * np.sum(w_k * I[i] * I[i - d])

    return ell, cl


def shell_cls_ccl(cosmo, z_bin_edges, lmax, n_band, weight = 'volume', l_limber = None,
                  n_ell_nonlimber = 120, n_q = 16, n_per_period = 8, k_cap = None, n_jobs = -1, verbose = 0):
    r"""
    Angular auto- and cross-spectra of tophat matter shells using CCL.

    Each shell :math:`i` is the projected overdensity
    :math:`\delta_i = \int \mathrm{d}\chi\, W_i(\chi)\,\delta(\chi\hat{n})`
    with a tophat window :math:`W_i` over :math:`[\chi_i^{\min},
    \chi_i^{\max}]`, normalised to unit integral. The exact (non-Limber)
    spectra are computed in linear theory, with unequal-time growth,

    .. math::

        C_\ell^{ij,\,\rm lin} = \frac{2}{\pi}\int \mathrm{d}k\, k^2
        P_{\rm lin}(k, 0)\, I_i(k) I_j(k), \qquad
        I_i(k) = \int \mathrm{d}\chi\, W_i(\chi) D(\chi) j_\ell(k\chi),

    and the nonlinear boost of each shell is applied through its Limber
    spectra,

    .. math::

        C_\ell^{ij} = R_\ell^{ij}\,
        \sqrt{C_\ell^{ii,\,\rm Limber,\,NL}\, C_\ell^{jj,\,\rm Limber,\,NL}},
        \qquad
        R_\ell^{ij} = \frac{C_\ell^{ij,\,\rm lin}}
        {\sqrt{C_\ell^{ii,\,\rm Limber,\,lin}\, C_\ell^{jj,\,\rm Limber,\,lin}}}.

    :math:`R_\ell^{ij}` is smooth in :math:`\ell`, so it is evaluated at
    ``n_ell_nonlimber`` multipoles and interpolated. Above ``l_limber`` the
    Limber approximation is used (:math:`R^{ii} = 1` and :math:`R^{ij} = 0`).
    For thin shells the Limber approximation fails as
    :math:`\chi/(\ell\,\Delta\chi)` (e.g. a 6 per cent excess in the
    auto-spectrum at :math:`\ell = 1000` for 90 Mpc shells at
    :math:`z \approx 2`), and adjacent shells, which are uncorrelated in the
    Limber approximation, stay correlated at a comparable level. The default
    therefore never switches to Limber.

    CCL is only used for distances, growth and the 3D matter power spectra,
    so any :class:`pyccl.Cosmology` (including its choice of nonlinear model
    and massive neutrinos) can be passed in. ``pyccl`` is imported lazily.

    Parameters
    ----------
    cosmo : pyccl.Cosmology
        Cosmology providing distances, growth, and linear and nonlinear
        matter power spectra.
    z_bin_edges : array_like
        Redshift edges of the shells, of length ``n_shells + 1``.
    lmax : int
        Maximum multipole.
    n_band : int
        Largest shell separation ``i - j`` for which spectra are computed.
    weight : {'volume', 'uniform', 'redshift'}, optional
        Radial weighting within each shell. ``'volume'`` (:math:`\propto
        \chi^2`) matches particle-count shells from simulations.
    l_limber : int, optional
        Multipole from which the Limber approximation is used. Defaults to
        ``lmax + 1``, i.e. exact spectra everywhere.
    n_ell_nonlimber : int, optional
        Number of multipoles at which :math:`R_\ell^{ij}` is evaluated
        explicitly; it is interpolated in between. All multipoles are used
        if this exceeds ``l_limber``.
    n_q : int, optional
        Gauss-Legendre nodes per shell for the Limber integrals. The
        non-Limber integrals use more nodes where needed to resolve the
        Bessel oscillations.
    n_per_period : int, optional
        Wavenumber samples per period of the fastest oscillation of the
        non-Limber integrand, :math:`2\pi/(\chi_i + \chi_j)`.
    k_cap : float, optional
        Largest wavenumber, in 1/Mpc, used in the non-Limber integrals. No
        cap by default.
    n_jobs : int, optional
        Number of parallel workers for the non-Limber integrals.
    verbose : int, optional
        Verbosity passed to joblib.

    Returns
    -------
    cls : numpy.ndarray
        Banded spectra with shape ``(n_shells, n_band + 1, lmax + 1)`` and
        ``cls[i, d] = C_ell(i, i - d)``, in the format expected by
        :class:`Vaanam.Kappa.ConditionalLognormalShells`.
    """

    ccl = import_pyccl('shell_cls_ccl')

    z_bin_edges = np.asarray(z_bin_edges, dtype = np.float64)
    n_shells    = z_bin_edges.size - 1
    chi_edges   = ccl.comoving_radial_distance(cosmo, 1 / (1 + z_bin_edges))
    ell         = np.arange(lmax + 1)
    n_jobs      = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()

    cls = np.zeros((n_shells, n_band + 1, lmax + 1))

    #-------------------------------------------------
    # Limber, nonlinear. Only overlapping shells (the autos) are nonzero
    #-------------------------------------------------
    limber_nl = np.zeros((n_shells, lmax + 1))
    for i in range(n_shells):
        limber_nl[i] = _limber(cosmo, ccl, chi_edges[i], chi_edges[i + 1], ell, n_q, weight, ccl.nonlin_matter_power)
        cls[i, 0]    = limber_nl[i]

    l_limber = lmax + 1 if l_limber is None else min(int(l_limber), lmax + 1)
    if l_limber <= 0:
        return cls

    #-------------------------------------------------
    # Exact linear spectra, l < l_limber
    #-------------------------------------------------
    if n_ell_nonlimber >= l_limber:
        ell_nl = np.arange(l_limber)
    else:
        ell_nl = np.unique(np.concatenate([np.arange(min(30, l_limber)),
                                           np.geomspace(30, l_limber - 1, n_ell_nonlimber - 30).astype(int)]))

    #Guard against shells starting at the observer
    chi_lo   = np.maximum(chi_edges[:-1], 0.5 * chi_edges[1:])
    k_extra  = 30 / np.min(np.diff(chi_edges)) #resolve line-of-sight modes across the thinnest shell
    k_max    = 1.5 * (ell_nl.max() + 10) / chi_lo + k_extra #per shell
    k_max    = k_max if k_cap is None else np.minimum(k_cap, k_max)

    logk_table  = np.linspace(np.log(1e-6), np.log(k_max.max() * 1.01), 4000)
    logpk_table = np.log(ccl.linear_matter_power(cosmo, np.exp(logk_table), 1.0))

    #Nodes dense enough to resolve j_ell(k chi) at the largest k a shell is integrated to: ~8 nodes per oscillation
    chi_nodes, wD_nodes, shell_slices, start = [], [], [], 0
    for i in range(n_shells):
        n_nodes  = max(n_q, int(np.ceil(8 * k_max[i] * (chi_edges[i + 1] - chi_edges[i]) / (2 * np.pi))))
        chi, a, dchi, W = _shell_quadrature(chi_edges[i], chi_edges[i + 1], n_nodes, weight, cosmo, ccl)
        chi_nodes.append(chi)
        wD_nodes.append(dchi * W * ccl.growth_factor(cosmo, a))
        shell_slices.append(slice(start, start + n_nodes))
        start += n_nodes

    chi_nodes = np.concatenate(chi_nodes)
    wD_nodes  = np.concatenate(wD_nodes)

    with joblib.parallel_backend("loky"):
        jobs    = [joblib.delayed(_nonlimber_single_ell)(l, n_band, chi_edges, chi_nodes, wD_nodes, shell_slices, logk_table, logpk_table,
                                                         k_extra, n_per_period, k_cap)
                   for l in ell_nl]
        outputs = joblib.Parallel(n_jobs = n_jobs, verbose = verbose)(jobs)

    exact = np.zeros((ell_nl.size, n_shells, n_band + 1))
    for o in outputs: exact[np.searchsorted(ell_nl, o[0])] = o[1]

    #Linear Limber with the same weights, to isolate the nonlinear boost
    limber_lin = np.zeros((ell_nl.size, n_shells))
    for i in range(n_shells):
        limber_lin[:, i] = _limber(cosmo, ccl, chi_edges[i], chi_edges[i + 1], ell_nl, n_q, weight, ccl.linear_matter_power)

    ell_out = np.arange(l_limber)
    for i in range(n_shells):
        for d in range(min(i, n_band) + 1):
            j = i - d
            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                R = np.nan_to_num(exact[:, i, d] / np.sqrt(limber_lin[:, i] * limber_lin[:, j]))
            if ell_nl.size != l_limber:
                R = interpolate.CubicSpline(ell_nl, R)(ell_out)
            cls[i, d, :l_limber] = R * np.sqrt(limber_nl[i, :l_limber] * limber_nl[j, :l_limber])

    return cls

