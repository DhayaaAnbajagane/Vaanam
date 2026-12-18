"""
Angular power spectra of lognormal fields and of their underlying Gaussian fields.

:func:`lognormal_gaussian_cl` and :func:`gaussian_lognormal_cl` convert between the two
through the exact relation between their correlation functions, which :func:`cl2corr` and
:func:`corr2cl` evaluate by Gauss-Legendre quadrature.
"""

import numpy as np

__all__ = ['cl2corr', 'corr2cl', 'lognormal_gaussian_cl', 'gaussian_lognormal_cl']


def _legendre_nodes(lmax, n_nodes = None):
    r"""
    Gauss-Legendre nodes and weights in :math:`\mu = \cos\theta`.

    The default of ``2*(lmax + 1)`` nodes integrates the product of two
    band-limited functions of degree ``lmax`` exactly, with some margin for
    the non-band-limited log transform.
    """

    n_nodes = 2 * (lmax + 1) if n_nodes is None else int(n_nodes)

    return np.polynomial.legendre.leggauss(n_nodes)


def _legendre_blocks(lmax, x, block_size = 256):
    r"""
    Yield ``(ell_start, P)`` with ``P[i, k] = P_{ell_start + i}(x_k)``.

    Uses the (stable) upward Bonnet recurrence, generating blocks of
    multipoles so the transforms below reduce to matrix products.
    """

    P_prev = np.ones_like(x)
    P_curr = x.copy()

    for l0 in range(0, lmax + 1, block_size):

        l1    = min(l0 + block_size, lmax + 1)
        block = np.empty((l1 - l0, x.size))

        for ell in range(l0, l1):

            if ell == 0:
                block[ell - l0] = 1.0
            elif ell == 1:
                block[ell - l0] = x
            else:
                P_next = ((2 * ell - 1) * x * P_curr - (ell - 1) * P_prev) / ell
                P_prev, P_curr = P_curr, P_next
                block[ell - l0] = P_curr

        yield l0, block


def cl2corr(cl, x):
    r"""
    Legendre synthesis of angular correlation functions.

    .. math::

        \xi(\mu) = \sum_\ell \frac{2\ell + 1}{4\pi}\, C_\ell\, P_\ell(\mu)

    Parameters
    ----------
    cl : array_like
        Angular power spectra with shape ``(lmax + 1,)`` or
        ``(n_spectra, lmax + 1)``, starting at :math:`\ell = 0`.
    x : array_like
        Values of :math:`\mu = \cos\theta` at which to evaluate the result.

    Returns
    -------
    xi : numpy.ndarray
        Correlation functions with shape ``(n_spectra, x.size)``, or
        ``(x.size,)`` for a one-dimensional input.
    """

    cl   = np.asarray(cl, dtype = np.float64)
    x    = np.asarray(x,  dtype = np.float64)
    one  = cl.ndim == 1
    cl   = np.atleast_2d(cl)
    lmax = cl.shape[1] - 1

    ell  = np.arange(lmax + 1)
    coef = cl * (2 * ell + 1) / (4 * np.pi)
    xi   = np.zeros((cl.shape[0], x.size))

    for l0, P in _legendre_blocks(lmax, x):
        xi += coef[:, l0:l0 + P.shape[0]] @ P

    return xi[0] if one else xi


def corr2cl(xi, x, w, lmax):
    r"""
    Legendre analysis of angular correlation functions by Gauss quadrature.

    .. math::

        C_\ell = 2\pi \sum_k w_k\, \xi(\mu_k)\, P_\ell(\mu_k)

    Parameters
    ----------
    xi : array_like
        Correlation functions evaluated at the Gauss-Legendre nodes ``x``,
        with shape ``(x.size,)`` or ``(n_spectra, x.size)``.
    x, w : array_like
        Gauss-Legendre nodes and weights.
    lmax : int
        Maximum multipole of the returned spectra.

    Returns
    -------
    cl : numpy.ndarray
        Angular power spectra with shape ``(n_spectra, lmax + 1)``, or
        ``(lmax + 1,)`` for a one-dimensional input.
    """

    xi  = np.asarray(xi, dtype = np.float64)
    one = xi.ndim == 1
    xiw = np.atleast_2d(xi) * w[None, :]
    cl  = np.zeros((xiw.shape[0], lmax + 1))

    for l0, P in _legendre_blocks(lmax, x):
        cl[:, l0:l0 + P.shape[0]] = xiw @ P.T

    cl *= 2 * np.pi

    return cl[0] if one else cl


def lognormal_gaussian_cl(cl, shift1 = 1.0, shift2 = None, n_nodes = None):
    r"""
    Angular power spectra of the Gaussian fields underlying lognormal fields.

    For lognormal fields :math:`\delta_i = \lambda_i
    [\exp(g_i - \sigma_i^2/2) - 1]` the correlation functions obey the exact
    relation

    .. math::

        \xi^{g_i g_j}(\theta) =
        \ln\left[1 + \frac{\xi^{\delta_i\delta_j}(\theta)}
        {\lambda_i\lambda_j}\right],

    which is applied in real space after a Legendre synthesis of the input
    spectra, followed by a Legendre analysis back to harmonic space.

    Parameters
    ----------
    cl : array_like
        Spectra :math:`C_\ell^{\delta_i\delta_j}` with shape
        ``(lmax + 1,)`` or ``(n_spectra, lmax + 1)``, starting at
        :math:`\ell = 0`.
    shift1, shift2 : float or array_like, optional
        Lognormal shifts :math:`\lambda_i, \lambda_j`. Either a scalar or one
        value per spectrum. ``shift2`` defaults to ``shift1``.
    n_nodes : int, optional
        Number of Gauss-Legendre nodes. Defaults to ``2*(lmax + 1)``.

    Returns
    -------
    cl_g : numpy.ndarray
        Spectra :math:`C_\ell^{g_i g_j}` with the same shape as ``cl``.

    Raises
    ------
    ValueError
        If :math:`1 + \xi/(\lambda_i\lambda_j) \leq 0` anywhere, in which case
        no lognormal field with the requested spectra exists.
    """

    cl   = np.asarray(cl, dtype = np.float64)
    one  = cl.ndim == 1
    cl   = np.atleast_2d(cl)
    lmax = cl.shape[1] - 1

    shift2 = shift1 if shift2 is None else shift2
    norm   = (np.broadcast_to(shift1, cl.shape[:1]) * np.broadcast_to(shift2, cl.shape[:1]))[:, None]

    x, w = _legendre_nodes(lmax, n_nodes)
    arg  = 1 + cl2corr(cl, x) / norm

    if np.any(arg <= 0):
        raise ValueError("1 + xi/(shift1*shift2) <= 0 for some angles; spectra are not lognormal-compatible")

    cl_g = corr2cl(np.log(arg), x, w, lmax)

    return cl_g[0] if one else cl_g


def gaussian_lognormal_cl(cl_g, shift1 = 1.0, shift2 = None, n_nodes = None):
    r"""
    Inverse of :func:`lognormal_gaussian_cl`.

    .. math::

        \xi^{\delta_i\delta_j}(\theta) = \lambda_i\lambda_j
        \left[\exp\left(\xi^{g_i g_j}(\theta)\right) - 1\right]

    Parameters
    ----------
    cl_g : array_like
        Gaussian-field spectra with shape ``(lmax + 1,)`` or
        ``(n_spectra, lmax + 1)``.
    shift1, shift2 : float or array_like, optional
        Lognormal shifts, as in :func:`lognormal_gaussian_cl`.
    n_nodes : int, optional
        Number of Gauss-Legendre nodes. Defaults to ``2*(lmax + 1)``.

    Returns
    -------
    cl : numpy.ndarray
        Lognormal-field spectra with the same shape as ``cl_g``.
    """

    cl_g = np.asarray(cl_g, dtype = np.float64)
    one  = cl_g.ndim == 1
    cl_g = np.atleast_2d(cl_g)
    lmax = cl_g.shape[1] - 1

    shift2 = shift1 if shift2 is None else shift2
    norm   = (np.broadcast_to(shift1, cl_g.shape[:1]) * np.broadcast_to(shift2, cl_g.shape[:1]))[:, None]

    x, w = _legendre_nodes(lmax, n_nodes)
    cl   = corr2cl(norm * np.expm1(cl2corr(cl_g, x)), x, w, lmax)

    return cl[0] if one else cl
