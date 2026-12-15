import numpy as np
import healpy as hp
import joblib, os, gc

from ..utils import BaseMemmapParallel
from ..Kappa.RayTracing import move_on_sphere, _local_frame

__all__ = ['deflect_from_kappa', 'MakeLensedCMB']


def deflect_from_kappa(kappa, lmax = None, iter = 3):
    r"""
    Born-approximation deflected positions from a convergence map.

    The lensing potential is :math:`\psi_{\ell m} = -2\kappa_{\ell
    m}/[\ell(\ell+1)]` and each pixel centre :math:`\boldsymbol{\theta}` is
    mapped to :math:`\boldsymbol{\beta} = \boldsymbol{\theta} - \nabla\psi`
    along a great circle, i.e. the usual remapping
    :math:`\tilde{X}(\hat{n}) = X(\hat{n} + \nabla\phi)` with
    :math:`\phi = -\psi`. The output has the same format as the ``'beta'``
    and ``'rotation'`` outputs of :class:`Vaanam.Kappa.MakeRayTracedShells`.

    Parameters
    ----------
    kappa : array_like
        HEALPix convergence map, e.g. from :class:`Vaanam.Kappa.MakeKappaMap`.
    lmax : int, optional
        Maximum multipole of the potential. Defaults to ``3 * NSIDE - 1``.
    iter : int, optional
        Number of iterations of :func:`healpy.map2alm`.

    Returns
    -------
    theta, phi : numpy.ndarray
        Deflected angular positions, in radians.
    rotation : numpy.ndarray
        Parallel-transport angle of the local frame along the deflection.
    """

    nside = hp.npix2nside(len(kappa))
    lmax  = 3 * nside - 1 if lmax is None else lmax
    ell   = hp.Alm.getlm(lmax)[0]

    k_lm = hp.map2alm(np.asarray(kappa, dtype = np.float64), lmax = lmax, iter = iter)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        psi_lm = np.where(ell > 0, -2 * k_lm / (ell * (ell + 1.)), 0)

    _, a_t, a_p = hp.alm2map_der1(psi_lm, nside, lmax = lmax)
    pos = np.stack(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))), axis = 1)

    pos, rotation = move_on_sphere(pos, -np.stack([a_t, a_p], axis = 1))
    theta, phi    = hp.vec2ang(pos)

    return theta, phi, rotation


def _remap_chunk(start, stop, theta, phi, rotation, maps_path, nside_hi, pol):
    r"""
    Evaluate the unlensed maps at the deflected positions of one chunk.

    Polarization is interpolated as the 3D symmetric traceless tensor
    :math:`Q(\hat{e}_\theta\hat{e}_\theta - \hat{e}_\phi\hat{e}_\phi) +
    U(\hat{e}_\theta\hat{e}_\phi + \hat{e}_\phi\hat{e}_\theta)`, so that the
    differing local frames of neighbouring pixels (relevant near the poles)
    are accounted for.
    """

    maps = np.load(maps_path, mmap_mode = 'r')
    th, ph = theta[start:stop], phi[start:stop]

    pix, w = hp.get_interp_weights(nside_hi, th, ph)
    T = np.sum(w * maps[0][pix], axis = 0)

    if not pol:
        return start, T, None, None

    e_t, e_p = _local_frame(hp.ang2vec(th, ph))

    P = 0
    for k in range(4):
        nt, np_ = _local_frame(np.stack(hp.pix2vec(nside_hi, pix[k]), axis = 1))
        Qk, Uk  = maps[1][pix[k]], maps[2][pix[k]]
        P = P + w[k][:, None, None] * (Qk[:, None, None] * (nt[:, :, None] * nt[:, None, :] - np_[:, :, None] * np_[:, None, :])
                                       + Uk[:, None, None] * (nt[:, :, None] * np_[:, None, :] + np_[:, :, None] * nt[:, None, :]))

    Pe_t = np.einsum('nij,nj->ni', P, e_t)
    Pe_p = np.einsum('nij,nj->ni', P, e_p)
    Q = 0.5 * (np.sum(e_t * Pe_t, 1) - np.sum(e_p * Pe_p, 1))
    U = np.sum(e_t * Pe_p, 1)

    #Rotate from the local frame at beta to the parallel-transported observer frame
    if rotation is not None:
        c, s = np.cos(2 * rotation[start:stop]), np.sin(2 * rotation[start:stop])
        Q, U = c * Q + s * U, -s * Q + c * U

    return start, T, Q, U


class MakeLensedCMB(BaseMemmapParallel):
    r"""
    Lensed CMB temperature and polarization maps by remapping.

    The unlensed fields are evaluated at the deflected positions
    :math:`\boldsymbol{\beta}(\boldsymbol{\theta})` of rays traced to the
    last scattering surface,

    .. math::

        \tilde{T}(\boldsymbol{\theta}) = T(\boldsymbol{\beta}), \qquad
        (\tilde{Q} + i\tilde{U})(\boldsymbol{\theta}) =
        (Q + iU)(\boldsymbol{\beta})\, e^{-2i\rho},

    where :math:`\rho` is the angle of the parallel-transported observer
    frame in the local :math:`(\hat{\theta}, \hat{\phi})` basis at
    :math:`\boldsymbol{\beta}`. The positions and :math:`\rho` come from the
    ``'beta'`` and ``'rotation'`` outputs of
    :class:`Vaanam.Kappa.MakeRayTracedShells`, or from
    :func:`deflect_from_kappa` in the Born approximation.

    The unlensed maps are synthesised on a HEALPix grid ``upsample`` times
    finer than the output, and interpolated bilinearly at the deflected
    positions. Bilinear interpolation acts as a smoothing that depends only
    on :math:`\ell/N_{\rm side, hi}`: the power at :math:`\ell = N_{\rm
    side}` (:math:`2N_{\rm side}`) of the output is suppressed by 6 (22),
    1.6 (6) and 0.4 (1.5) per cent for ``upsample`` = 2, 4 and 8.

    Parameters
    ----------
    cls : array_like, optional
        Unlensed spectra ``[TT, EE, BB, TE]`` starting at :math:`\ell = 0`
        (or only ``TT`` for temperature-only maps), in the ordering of
        :func:`healpy.synalm` with ``new = True``.
    alms : array_like, optional
        Unlensed harmonic coefficients ``[T, E, B]`` (or ``T``), used instead
        of drawing them from ``cls``.
    lmax : int, optional
        Maximum multipole of the unlensed fields. Defaults to the length of
        ``cls`` or ``alms``.
    upsample : int, optional
        Ratio of the interpolation grid resolution to the output resolution.
    seed : int, optional
        Seed for drawing the unlensed fields.
    n_jobs, tmp_path, max_nbytes, verbose
        Passed to :class:`BaseMemmapParallel`.
    """

    def __init__(self, cls = None, alms = None, lmax = None, upsample = 4, seed = None,
                 n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

        assert (cls is None) != (alms is None), "Provide exactly one of cls or alms"

        if alms is None:
            cls  = np.atleast_2d(cls)
            lmax = cls.shape[1] - 1 if lmax is None else lmax
            pol  = cls.shape[0] > 1
            state = np.random.get_state(); np.random.seed(seed)
            alms  = hp.synalm(cls if pol else cls[0], lmax = lmax, new = True)
            np.random.set_state(state)
        else:
            alms = np.asarray(alms)
            pol  = alms.ndim == 2
            lmax = hp.Alm.getlmax(alms.shape[-1]) if lmax is None else lmax

        self.alms     = np.atleast_2d(alms)
        self.lmax     = lmax
        self.pol      = pol
        self.upsample = upsample


    def unlensed(self, NSIDE):
        r"""
        Unlensed maps at resolution ``NSIDE``.

        Returns
        -------
        maps : numpy.ndarray
            ``[T, Q, U]`` maps, or ``[T]`` for temperature only.
        """

        if self.pol:
            return np.array(hp.alm2map(list(self.alms), NSIDE, lmax = self.lmax, pol = True))

        return np.atleast_2d(hp.alm2map(self.alms[0], NSIDE, lmax = self.lmax))


    def process(self, theta, phi, rotation = None):
        r"""
        Lens the CMB with the given deflected positions.

        Parameters
        ----------
        theta, phi : array_like
            Deflected positions of the rays at the last scattering surface,
            one per output HEALPix pixel (in ring ordering), in radians.
        rotation : array_like, optional
            Parallel-transport angle of each ray. Only used for polarization,
            where it should be supplied.

        Returns
        -------
        maps : numpy.ndarray
            Lensed ``[T, Q, U]`` maps, or ``[T]`` for temperature only.
        """

        NSIDE    = hp.npix2nside(len(theta))
        nside_hi = self.upsample * NSIDE
        npix     = len(theta)

        maps_path = self.tmp_path + '/tmp_cmbmaps_%d.npy' % np.random.randint(2**60)
        np.save(maps_path, self.unlensed(nside_hi)); gc.collect()

        theta = np.asarray(theta, dtype = np.float64)
        phi   = np.asarray(phi,   dtype = np.float64)
        if rotation is not None: rotation = np.asarray(rotation, dtype = np.float64)

        chunk  = int(np.ceil(npix / (4 * self.n_jobs)))
        out    = np.zeros((3 if self.pol else 1, npix))

        with joblib.parallel_backend("loky"):
            jobs    = [joblib.delayed(_remap_chunk)(i, min(i + chunk, npix), theta, phi, rotation, maps_path, nside_hi, self.pol)
                       for i in range(0, npix, chunk)]
            outputs = self.JoblibParallel(jobs)

        for start, T, Q, U in outputs:
            stop = start + T.size
            out[0, start:stop] = T
            if self.pol:
                out[1, start:stop] = Q
                out[2, start:stop] = U

        os.remove(maps_path)

        return out
