"""
Fast and reproducible random sampling.

:func:`poisson_sample_fast` transforms uniform variates into Poisson samples, and
:func:`keyed_uniform` generates uniform variates deterministically from a seed and pixel and
object identifiers.
"""

import numpy as np
from numba import njit
from scipy import stats

__all__ = ['poisson_sample_fast', 'keyed_uniform']

@njit
def _poisson_ppf_scalar(u, lam, max_iter):

    r"""
    Evaluate one Poisson inverse cumulative distribution by recurrence.

    Parameters
    ----------
    u : float
        Uniform variate used as the cumulative-probability target.
    lam : float
        Poisson expectation value.
    max_iter : int
        Maximum number of recurrence steps.

    Returns
    -------
    k : int
        Poisson quantile. The sentinel value ``-99`` indicates that the
        recurrence could not be evaluated reliably.

    Notes
    -----
    The probability mass is generated recursively from
    :math:`P(0)=\exp(-\lambda)` until the cumulative probability exceeds
    ``u``.
    """


    if lam <  0.0: return -99
    if lam == 0.0: return 0

    p = np.exp(-lam)
    if p == 0.0: return -99

    cdf = p
    k = 0

    while u > cdf:
        k += 1
        if k > max_iter: return -99

        p *= lam / k
        new_cdf = cdf + p

        if (p == 0.0) or (new_cdf == cdf): return -99

        cdf = new_cdf

    return k


@njit
def _poisson_ppf_vectorized(u, lam, max_iter):

    r"""
    Evaluate the recurrence-based Poisson quantile element by element.

    Parameters
    ----------
    u : numpy.ndarray
        One-dimensional array of uniform variates.
    lam : numpy.ndarray
        One-dimensional array of Poisson expectation values.
    max_iter : int
        Maximum number of recurrence steps per element.

    Returns
    -------
    out : numpy.ndarray
        Integer Poisson quantiles. Failed elements contain ``-99``.
    """


    out = np.empty(u.size, dtype=np.int64)
    for i in range(u.size): out[i] = _poisson_ppf_scalar(u[i], lam[i], max_iter)

    return out


def poisson_sample_fast(u, lam, max_iter = 10_000):

    r"""
    Transform uniform variates into Poisson samples.

    A Numba-compiled recurrence handles the common case. Elements that
    underflow, stall, or exceed the iteration limit are evaluated with
    :func:`scipy.stats.poisson.ppf`.

    Parameters
    ----------
    u : array_like
        Uniform variates with values between zero and one.
    lam : array_like
        Poisson expectation values with the same shape as ``u``.
    max_iter : int, optional
        Maximum number of recurrence steps before using the SciPy fallback.

    Returns
    -------
    flat : numpy.ndarray
        Poisson samples with the same shape as ``u`` and integer dtype.

    Raises
    ------
    ValueError
        If ``u`` and ``lam`` do not have identical shapes.
    """

    u     = np.asarray(u,   dtype = np.float64)
    lam   = np.asarray(lam, dtype = np.float64)

    if u.shape != lam.shape:
        raise ValueError("u and lam must have the same shape")

    flat = _poisson_ppf_vectorized(u.ravel(), lam.ravel(), max_iter)
    msk  = (flat == -99)
    
    #Any stragglers that the above didn't manage, let's
    #handle with the scipy method directly.
    if msk.sum() > 0:
        flat[msk] = stats.poisson.ppf(u[msk], lam.ravel()[msk])

    flat = flat.reshape(u.shape)

    return flat

#Run it once to compile it properly.
poisson_sample_fast([0.1, 0.4, 0.7], [3, 5, 10], max_iter = 100)



UINT64 = np.uint64

def _splitmix64(x):

    r"""
    Hash unsigned 64-bit integers with the SplitMix64 mixing function.

    Parameters
    ----------
    x : array_like
        Scalar or array convertible to ``numpy.uint64``.

    Returns
    -------
    x : numpy.ndarray or numpy.uint64
        Deterministically mixed unsigned 64-bit values.
    """

    x = (x + UINT64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> UINT64(30))) * UINT64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> UINT64(27))) * UINT64(0x94D049BB133111EB)
    x = x ^ (x >> UINT64(31))
    return x

def keyed_uniform(seed, pixel_ids, object_ids):
    """
    seed: scalar integer
    pixel_ids: array broadcastable with object_ids
    object_ids: array broadcastable with pixel_ids

    returns float64 uniforms in (0,1)
    """
    key = (
        UINT64(seed)
        ^ (UINT64(pixel_ids) * UINT64(0x9E3779B97F4A7C15))
        ^ (UINT64(object_ids) * UINT64(0xBF58476D1CE4E5B9))
    )

    h = _splitmix64(key)

    # Map top 53 bits to float64 in (0,1)
    return ((h >> UINT64(11)).astype(np.float64) + 0.5) / 2.0**53