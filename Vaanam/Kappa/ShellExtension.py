"""
Extension of a simulated lightcone to high redshift with lognormal shells.

:class:`ConditionalLognormalShells` implements the method of Fusari, Jeffrey & Joachimi
(2026): matter shells beyond the end of the lightcone are drawn as correlated lognormal
fields, each conditioned on the preceding shells.
"""

import numpy as np
import healpy as hp
import warnings
from astropy.cosmology import Flatw0waCDM
from astropy import units as u

from ..utils import lognormal_gaussian_cl, sht

__all__ = ['ConditionalLognormalShells']


class ConditionalLognormalShells(object):
    r"""
    Extend a simulated lightcone to high redshift with conditionally sampled
    lognormal shells.

    Implements the method of Fusari, Jeffrey & Joachimi (2026). Matter shells
    beyond the end of a simulated lightcone are modelled as correlated
    lognormal fields,

    .. math::

        \delta_i = \lambda_i\left[\exp\left(g_i - \sigma_{g,i}^2/2\right) - 1\right],

    where the :math:`g_i` are jointly Gaussian. Each new shell :math:`s` is
    drawn from its Gaussian conditional distribution given the preceding
    shells within a comoving correlation length :math:`\Delta\chi_{\rm corr}`,
    starting from the (Gaussianised) simulation shells at the boundary,
    :math:`g_i = \ln(1 + \delta_i/\lambda_i) - \langle\ln(1 +
    \delta_i/\lambda_i)\rangle`. For every :math:`(\ell, m)`,

    .. math::

        a^{(s)}_{\ell m} \,|\, \boldsymbol{a}_{\ell m} \sim
        \mathcal{N}\left(\boldsymbol{\Sigma}_{12}^\top
        (\boldsymbol{\Sigma}_{11} + \varepsilon_\ell I)^{-1}
        \boldsymbol{a}_{\ell m},\;
        \Sigma_{22} - \boldsymbol{\Sigma}_{12}^\top
        (\boldsymbol{\Sigma}_{11} + \varepsilon_\ell I)^{-1}
        \boldsymbol{\Sigma}_{12}\right),

    with covariance blocks given by the spectra :math:`C_\ell^{g_i g_j}` of
    the Gaussian fields, and :math:`\varepsilon_\ell` a fraction of the mean
    diagonal of :math:`\boldsymbol{\Sigma}_{11}`. Large-scale structure in the
    simulation therefore continues smoothly across the boundary, and fades at
    the rate set by the cross-shell correlations.

    Parameters
    ----------
    cls : array_like or callable
        Angular spectra :math:`C_\ell^{\delta_i\delta_j}` of all shells
        (simulated and generated), indexed consistently with ``z_bin_edges``.
        Either a banded array of shape ``(n_shells, n_band + 1, lmax + 1)``
        with ``cls[i, d] = C_ell(i, i - d)`` (see
        :func:`Vaanam.utils.shell_cls_ccl`), or a function ``cls(i, j)``.
    z_bin_edges : array_like
        Redshift edges of all shells, simulated followed by generated.
    n_base : int
        Number of simulated shells, i.e. the first ``n_base`` shells of
        ``z_bin_edges``.
    OmegaM, h, w0, wa : float
        Cosmology used to convert redshifts to comoving distances.
    corr_length : float, optional
        Correlation length :math:`\Delta\chi_{\rm corr}`, in Mpc/h. Each new
        shell is conditioned on all preceding shells whose comoving centres
        lie within this distance of its own.
    max_window : int, optional
        Maximum number of conditioning shells.
    shift : float or array_like, optional
        Lognormal shift :math:`\lambda_i`, scalar or one value per shell.
    lmax : int, optional
        Maximum multipole. Defaults to ``3 * NSIDE - 1`` of the base shells,
        limited by the multipoles in ``cls``.
    pixwin : bool, optional
        Multiply the target spectra by the squared HEALPix pixel window, so
        the generated shells are pixelised like the simulated ones.
    eps : float, optional
        Diagonal regularisation of :math:`\boldsymbol{\Sigma}_{11}`, as a
        fraction of its mean diagonal at each multipole.
    seed : int, optional
        Seed of the random number generator.
    n_nodes : int, optional
        Gauss-Legendre nodes of the lognormal spectrum transform.

    Attributes
    ----------
    windows : list of numpy.ndarray
        For each generated shell, the indices of its conditioning shells.
    """

    def __init__(self, cls, z_bin_edges, n_base, OmegaM, h, w0 = -1., wa = 0., corr_length = 400., max_window = 8,
                 shift = 1.0, lmax = None, pixwin = True, eps = 0.01, seed = None, n_nodes = None):

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = np.asarray(z_bin_edges, dtype = np.float64)
        self.n_shells       = self.z_bin_edges.size - 1
        self.n_base         = int(n_base)
        self.cls            = cls
        self.corr_length    = corr_length / h #To Mpc
        self.max_window     = max_window
        self.shift          = np.broadcast_to(np.asarray(shift, dtype = np.float64), (self.n_shells,))
        self.lmax           = lmax
        self.pixwin         = pixwin
        self.eps            = eps
        self.seed           = seed
        self.n_nodes        = n_nodes

        assert 0 < self.n_base < self.n_shells, "Need at least one simulated and one generated shell"

        comoving_edges       = self.cosmo_fiducial.comoving_distance(self.z_bin_edges).value
        self.comoving_center = 0.5 * (comoving_edges[1:] + comoving_edges[:-1])

        #Conditioning window of each generated shell: preceding shells within corr_length, at most max_window
        self.windows = []
        for s in range(self.n_base, self.n_shells):
            j   = np.arange(s)
            sel = j[(self.comoving_center[s] - self.comoving_center[j]) <= self.corr_length][-self.max_window:]
            if sel.size == 0: sel = np.array([s - 1])
            self.windows.append(sel)

        self.n_band = max(s - w[0] for s, w in zip(range(self.n_base, self.n_shells), self.windows))
        self.first  = min(w[0] for w in self.windows)


    @property
    def z_bin_edges_generated(self):
        r"""Redshift edges of the generated shells."""
        return self.z_bin_edges[self.n_base:]


    def _cl(self, i, j):
        r"""Input spectrum :math:`C_\ell^{\delta_i\delta_j}`."""

        if callable(self.cls):
            return np.asarray(self.cls(i, j), dtype = np.float64)

        i, j = max(i, j), min(i, j)
        assert i - j < self.cls.shape[1], f"Spectra are needed for shell separations up to {self.n_band}, but cls only has {self.cls.shape[1] - 1}"

        return np.asarray(self.cls[i, i - j], dtype = np.float64)


    def gaussian_cls(self, lmax, nside):
        r"""
        Spectra of the Gaussian fields for all pairs within the windows.

        Parameters
        ----------
        lmax : int
            Maximum multipole.
        nside : int
            HEALPix resolution, for the pixel window.

        Returns
        -------
        cl_g : dict
            Maps ``(i, j)`` with ``i >= j`` to :math:`C_\ell^{g_i g_j}`.
        """

        pairs = set()
        for s, w in zip(range(self.n_base, self.n_shells), self.windows):
            idx = np.concatenate([w, [s]])
            pairs.update((max(a, b), min(a, b)) for a in idx for b in idx)
        pairs = sorted(pairs)

        cl = np.array([self._cl(i, j) for i, j in pairs])
        assert cl.shape[1] >= lmax + 1, f"Spectra only go up to ell = {cl.shape[1] - 1} < lmax = {lmax}"
        cl = cl[:, :lmax + 1]

        if self.pixwin:
            cl = cl * hp.pixwin(nside, lmax = lmax)[None, :]**2

        shifts = np.array([[self.shift[i], self.shift[j]] for i, j in pairs])
        cl_g   = lognormal_gaussian_cl(cl, shifts[:, 0], shifts[:, 1], n_nodes = self.n_nodes)

        return {p : c for p, c in zip(pairs, cl_g)}


    def conditional_weights(self, cl_g, lmax):
        r"""
        Regression weights and conditional variances of the generated shells.

        Parameters
        ----------
        cl_g : dict
            Output of :meth:`gaussian_cls`.
        lmax : int
            Maximum multipole.

        Returns
        -------
        weights : list of numpy.ndarray
            For each generated shell, an array of shape
            ``(len(window), lmax + 1)`` holding
            :math:`(\boldsymbol{\Sigma}_{11} + \varepsilon I)^{-1}
            \boldsymbol{\Sigma}_{12}`.
        variances : list of numpy.ndarray
            Conditional variances :math:`\sigma^2_\ell`, clipped at zero.
        sigma2 : numpy.ndarray
            One-point variances :math:`\sigma_{g,s}^2` of the generated
            shells, excluding the monopole.
        """

        g  = lambda i, j: cl_g[(max(i, j), min(i, j))]
        ell = np.arange(lmax + 1)

        weights, variances, sigma2 = [], [], []

        for s, w in zip(range(self.n_base, self.n_shells), self.windows):

            K   = w.size
            S11 = np.empty((lmax + 1, K, K))
            S12 = np.empty((lmax + 1, K))
            for a in range(K):
                S12[:, a] = g(s, w[a])
                for b in range(K):
                    S11[:, a, b] = g(w[a], w[b])
            S22 = g(s, s)

            diag = np.mean(np.diagonal(S11, axis1 = 1, axis2 = 2), axis = 1)
            S11  = S11 + (self.eps * diag)[:, None, None] * np.eye(K)[None]

            #Unconstrained multipoles (e.g. a zero monopole) get zero weight
            good = np.all(np.isfinite(S11), axis = (1, 2)) & (diag > 0)
            A    = np.zeros((lmax + 1, K))
            A[good] = np.linalg.solve(S11[good], S12[good][..., None])[..., 0]

            var  = np.clip(S22 - np.sum(S12 * A, axis = 1), 0, None)

            weights.append(A.T)
            variances.append(var)
            sigma2.append(np.sum((2 * ell[1:] + 1) / (4 * np.pi) * S22[1:]))

        return weights, variances, np.array(sigma2)


    def iterate(self, base_shells):
        r"""
        Generate the new shells one at a time.

        Only the conditioning window is held in memory, so the shells can be
        passed directly to :class:`MakeKappaMap` or
        :class:`MakeRayTracedShells` without being stored.

        Parameters
        ----------
        base_shells : array_like
            Simulated overdensity shells with shape ``(n_base, n_pix)``,
            ordered as ``z_bin_edges``. Only the shells in the first
            conditioning window are read, so a memory map is fine.

        Yields
        ------
        delta : numpy.ndarray
            Overdensity map of each generated shell, in order of increasing
            redshift.
        """

        assert len(base_shells) == self.n_base, f"Expected {self.n_base} base shells, got {len(base_shells)}"

        nside = hp.npix2nside(len(base_shells[self.n_base - 1]))
        lmax  = 3 * nside - 1 if self.lmax is None else self.lmax
        if not callable(self.cls): lmax = min(lmax, self.cls.shape[-1] - 1)

        cl_g = self.gaussian_cls(lmax, nside)
        weights, variances, sigma2 = self.conditional_weights(cl_g, lmax)
        del cl_g

        rng      = np.random.default_rng(self.seed)
        ell, emm = hp.Alm.getlm(lmax)

        #Gaussianise the base shells in the first window
        alms = {}
        for j in range(self.first, self.n_base):
            arg = 1 + np.asarray(base_shells[j], dtype = np.float64) / self.shift[j]
            bad = arg <= 0
            if np.any(bad):
                warnings.warn(f"Base shell {j} has {np.sum(bad)} pixels with delta <= -shift. Clipping before the log transform.")
                arg[bad] = np.min(arg[~bad])
            gj = np.log(arg)
            alms[j]    = sht.map2alm(gj - np.mean(gj), lmax = lmax)
            alms[j][0] = 0
            del arg, gj

        for n, (s, w) in enumerate(zip(range(self.n_base, self.n_shells), self.windows)):

            A    = weights[n]
            mean = 0
            for k, j in enumerate(w):
                mean = mean + A[k][ell] * alms[j]

            sig   = np.sqrt(variances[n])[ell]
            noise = rng.standard_normal(ell.size) + 1j * rng.standard_normal(ell.size)
            noise[emm == 0] = np.sqrt(2) * noise[emm == 0].real
            a_s    = mean + sig / np.sqrt(2) * noise
            a_s[0] = 0

            g_s   = sht.alm2map(a_s, nside, lmax = lmax)
            delta = self.shift[s] * np.expm1(g_s - sigma2[n] / 2)

            #Keep only what later windows need
            alms[s] = a_s
            needed  = set(np.concatenate(self.windows[n + 1:])) if n + 1 < len(self.windows) else set()
            for j in list(alms):
                if j not in needed: del alms[j]

            yield delta


    def process(self, base_shells):
        r"""
        Generate all new shells.

        Parameters
        ----------
        base_shells : array_like
            Simulated overdensity shells, as in :meth:`iterate`.

        Returns
        -------
        delta : numpy.ndarray
            Generated overdensity shells with shape
            ``(n_shells - n_base, n_pix)``.
        """

        return np.array([d for d in self.iterate(base_shells)])
