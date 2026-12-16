import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
from astropy import units as u
import joblib, os, gc

from ..utils import BaseMemmapParallel
from .Kappa import kappa_prefactor

__all__ = ['MakeRayTracedShells', 'shell_redshifts', 'move_on_sphere']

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


def _raytrace_chunk(start, stop, NSIDE, state_path, init, record, maps, step):
    r"""
    Process the rays ``[start, stop)`` for one plane of the recurrence.

    Parameters
    ----------
    start, stop : int
        Ray (= output pixel) index range.
    NSIDE : int
        HEALPix resolution of the ray grid.
    state_path : str
        Path to the memory-mapped ray state.
    init : bool
        Whether to initialise the rays at the pixel centres.
    record : tuple or None
        ``(index, {name: path})`` of a source plane at which to write outputs.
    maps : tuple or None
        ``(path, nside, interp)`` of the deflection/shear maps of a lens
        plane, or ``None`` for a plane without deflection.
    step : tuple or None
        ``(f, g)`` coefficients of the recurrence to the next plane, or
        ``None`` if there is no next plane.
    """

    state = np.load(state_path, mmap_mode = 'r+')

    if init:
        S = np.zeros((stop - start, _NSTATE))
        S[:, _POS]   = np.stack(hp.pix2vec(NSIDE, np.arange(start, stop)), axis = 1)
        S[:, _APREV] = [1, 0, 0, 1]
        S[:, _ACURR] = [1, 0, 0, 1]
    else:
        S = np.array(state[start:stop])

    pos      = S[:, _POS]
    e_t, e_p = _local_frame(pos)

    #----------------------------------------
    # Record source-plane quantities
    #----------------------------------------
    if record is not None:

        idx, paths = record

        #Express the output index in the parallel-transported observer frame
        A = _rotate(np.cos(S[:, _ROT]), -np.sin(S[:, _ROT]), S[:, _ACURR])

        vals = {'kappa'    : 1 - 0.5 * (A[:, 0] + A[:, 3]),
                'gamma1'   : 0.5 * (A[:, 3] - A[:, 0]),
                'gamma2'   : -0.5 * (A[:, 1] + A[:, 2]),
                'omega'    : 0.5 * (A[:, 1] - A[:, 2]),
                'rotation' : S[:, _ROT]}

        for name, path in paths.items():
            out = np.load(path, mmap_mode = 'r+')
            if name == 'beta':
                theta, phi = hp.vec2ang(pos)
                out[idx, 0, start:stop] = theta
                out[idx, 1, start:stop] = phi
            else:
                out[idx, start:stop] = vals[name]
            out.flush(); del out

    #----------------------------------------
    # Propagate to the next plane
    #----------------------------------------
    if step is not None:

        f, g = step
        n    = stop - start

        if maps is not None:

            path, nside_map, interp = maps
            M = np.load(path, mmap_mode = 'r')
            theta, phi = hp.vec2ang(pos)

            if interp == 'bilinear':
                pix, w = hp.get_interp_weights(nside_map, theta, phi)
            elif interp == 'ngp':
                pix, w = hp.ang2pix(nside_map, theta, phi)[None], np.ones((1, n))
            else:
                raise ValueError(f"Unknown interpolation {interp}")

            #The maps hold components in the local (theta, phi) basis of each map pixel.
            #Each neighbour's vector/tensor is projected onto the basis at the ray,
            #P[a, c] = e_a(ray) . e_c(pixel), which is the same as interpolating the
            #Cartesian components and avoids the coordinate singularity at the poles.
            a_loc = np.zeros((n, 2))
            U     = np.zeros((n, 4))
            for k in range(pix.shape[0]):
                nt, npf = _local_frame(np.stack(hp.pix2vec(nside_map, pix[k]), axis = 1))
                P_tt, P_tp = np.sum(e_t * nt, 1), np.sum(e_t * npf, 1)
                P_pt, P_pp = np.sum(e_p * nt, 1), np.sum(e_p * npf, 1)
                a_t, a_p, U_tt, U_tp, U_pp = (np.asarray(M[c, pix[k]], dtype = np.float64) for c in range(5))

                a_loc[:, 0] += w[k] * (P_tt * a_t + P_tp * a_p)
                a_loc[:, 1] += w[k] * (P_pt * a_t + P_pp * a_p)

                #P U P^T, row-major
                X_tt, X_tp = P_tt * U_tt + P_tp * U_tp, P_tt * U_tp + P_tp * U_pp
                X_pt, X_pp = P_pt * U_tt + P_pp * U_tp, P_pt * U_tp + P_pp * U_pp
                U[:, 0] += w[k] * (X_tt * P_tt + X_tp * P_tp)
                U[:, 1] += w[k] * (X_tt * P_pt + X_tp * P_pp)
                U[:, 2] += w[k] * (X_pt * P_tt + X_pp * P_tp)
                U[:, 3] += w[k] * (X_pt * P_pt + X_pp * P_pp)

            del M

        else:
            U     = np.zeros((n, 4))
            a_loc = np.zeros((n, 2))

        #Recurrence (Hilbert et al. 2009; Schneider 2016) for the angular
        #displacement and the distortion matrix
        A_prev, A_curr = S[:, _APREV], S[:, _ACURR]

        d_new = (f - 1) * S[:, _D] - g * a_loc

        UA = np.stack([U[:, 0] * A_curr[:, 0] + U[:, 1] * A_curr[:, 2],
                       U[:, 0] * A_curr[:, 1] + U[:, 1] * A_curr[:, 3],
                       U[:, 2] * A_curr[:, 0] + U[:, 3] * A_curr[:, 2],
                       U[:, 2] * A_curr[:, 1] + U[:, 3] * A_curr[:, 3]], axis = 1)

        A_new = (1 - f) * A_prev + f * A_curr - g * UA

        #Move along the great circle defined by d_new, and parallel transport
        #the local basis (Becker 2013) so A and d stay in the local frame
        pos_new, rho = move_on_sphere(pos, d_new, e_t, e_p)
        c, sn = np.cos(rho), np.sin(rho)

        S[:, _POS]   = pos_new
        S[:, _D]     = np.stack([c * d_new[:, 0] - sn * d_new[:, 1], sn * d_new[:, 0] + c * d_new[:, 1]], axis = 1)
        S[:, _APREV] = _rotate(c, sn, A_curr)
        S[:, _ACURR] = _rotate(c, sn, A_new)
        S[:, _ROT]  += rho

    state[start:stop] = S
    state.flush()

    return start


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

    They are interpolated at the (deflected) ray positions, and the ray
    displacement and distortion matrix are parallel transported to the local
    :math:`(\hat{\theta}, \hat{\phi})` basis whenever a ray moves. To avoid
    the coordinate singularity at the poles, the vectors and tensors of the
    neighbouring map pixels are projected onto the local basis at the ray
    before being combined.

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
        HEALPix resolution at which the deflection and shear maps are
        synthesised from their harmonic coefficients. Defaults to the
        resolution of the density shells. A finer grid (e.g. ``2 * NSIDE``
        or more) reduces the smoothing from bilinear interpolation, which
        depends only on :math:`\ell/N_{\rm side}` of these maps.
    interp : {'bilinear', 'ngp'}, optional
        Interpolation of the deflection and shear maps at the ray positions.
        ``'bilinear'`` (as in Broxterman et al. 2024) smooths the maps once
        rays sit at arbitrary positions within pixels, with a power transfer
        that depends only on :math:`\ell/N_{\rm side}` of the lens maps:
        about 0.4, 1.5 and 6 per cent suppression at :math:`\ell/N_{\rm
        side} = 1/8, 1/4` and :math:`1/2`. Use ``nside_maps`` to push this
        beyond the multipoles of interest. ``'ngp'`` has no smoothing but is
        only accurate when deflections are small compared to the pixels.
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
    iter : int, optional
        Number of iterations of :func:`healpy.map2alm`.
    map_dtype : numpy dtype, optional
        Precision of the stored deflection and shear maps. The ray state is
        always double precision.
    chunk_size : int, optional
        Rays per parallel task. Defaults to an even split into
        ``4 * n_jobs`` tasks, with at least ``2**16`` rays each.
    n_jobs, tmp_path, max_nbytes, verbose
        Passed to :class:`BaseMemmapParallel`.

    Notes
    -----
    The ray state (14 doubles per ray) is kept in a memory-mapped file in
    ``tmp_path``, so the memory footprint is dominated by the harmonic
    transforms of a single plane.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, NSIDE, lmax = None, nside_maps = None, interp = 'bilinear', source_shells = 'all',
                 z_sources = None, outputs = ('kappa',), z_shell = 'inner', iter = 3, map_dtype = np.float32, chunk_size = None,
                 n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

        for o in outputs: assert o in _OUTPUTS, f"Unknown output {o}. Choose from {_OUTPUTS}"

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = np.asarray(z_bin_edges, dtype = np.float64)
        self.NSIDE          = NSIDE
        self.lmax           = lmax
        self.nside_maps     = nside_maps
        self.interp         = interp
        self.outputs        = tuple(outputs)
        self.iter           = iter
        self.map_dtype      = map_dtype
        self.chunk_size     = chunk_size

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


    def plane_maps(self, density, index, path):
        r"""
        Compute the deflection and shear maps of one lens plane.

        Parameters
        ----------
        density : array_like
            Overdensity map :math:`\delta` of the shell.
        index : int
            Shell index, used for the lensing weight.
        path : str
            Output ``.npy`` path. The array has shape ``(5, n_pix)`` holding
            :math:`(\alpha_\theta, \alpha_\phi, U_{\theta\theta},
            U_{\theta\phi}, U_{\phi\phi})` in the local basis of each pixel.

        Returns
        -------
        nside : int
            HEALPix resolution of the maps.
        """

        nside_in = hp.npix2nside(len(density))
        lmax     = 3 * nside_in - 1 if self.lmax is None else self.lmax
        nside    = nside_in if self.nside_maps is None else self.nside_maps

        pref  = self.kappa_pref_evaluated * self.comoving_center[index] * (1 + self.z_plane[index]) * self.dchi[index]
        K_lm  = hp.map2alm(pref * np.asarray(density, dtype = np.float64), lmax = lmax, iter = self.iter)

        ell   = hp.Alm.getlm(lmax)[0]
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            psi_lm = np.where(ell > 0, -2 * K_lm / (ell * (ell + 1.)), 0)
            gE_lm  = np.where(ell > 1, K_lm * np.sqrt((ell + 2.) * (ell - 1.) / (ell * (ell + 1.))), 0)

        #Reuse the file of the previous plane: re-creating it every plane is the dominant cost
        shape = (5, hp.nside2npix(nside))
        out   = np.load(path, mmap_mode = 'r+') if os.path.exists(path) else None
        if out is None or out.shape != shape or out.dtype != np.dtype(self.map_dtype):
            del out
            out = np.lib.format.open_memmap(path, mode = 'w+', dtype = self.map_dtype, shape = shape)

        #Deflection, alpha = grad psi
        _, out[0], out[1] = hp.alm2map_der1(psi_lm, nside, lmax = lmax); del psi_lm

        #Shear matrix, U = [[K + g1, g2], [g2, K - g1]] in the (theta, phi) basis
        K, g1, out[3] = hp.alm2map([K_lm, gE_lm, np.zeros_like(gE_lm)], nside, lmax = lmax, pol = True); del K_lm, gE_lm
        out[2] = K + g1
        out[4] = K - g1
        del K, g1; gc.collect()

        out.flush(); del out

        return nside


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

        NSIDE  = self.NSIDE
        npix   = hp.nside2npix(NSIDE)
        tag    = np.random.randint(2**60)
        chunk  = self.chunk_size if self.chunk_size is not None else max(int(np.ceil(npix / (4 * self.n_jobs))), 2**16) #avoid tiny tasks
        chunks = [(i, min(i + chunk, npix)) for i in range(0, npix, chunk)]
        n_src  = self.chi_source.size

        state_path = self.tmp_path + '/tmp_raystate_%d.npy' % tag
        maps_path  = self.tmp_path + '/tmp_raymaps_%d.npy'  % tag
        np.lib.format.open_memmap(state_path, mode = 'w+', dtype = np.float64, shape = (npix, _NSTATE))

        out_paths = {}
        for o in self.outputs:
            out_paths[o] = self.tmp_path + '/tmp_rayout_%s_%d.npy' % (o, tag)
            shape = (n_src, 2, npix) if o == 'beta' else (n_src, npix)
            np.lib.format.open_memmap(out_paths[o], mode = 'w+', dtype = np.float64, shape = shape)

        shells   = iter(density_shells)
        n_read   = 0
        chi_prev = 0.

        for n, (chi_curr, kind, index) in enumerate(self.events):

            maps = None
            if kind == 'lens':
                #Read shells in order. Shells are always consumed, even if
                #they come from an iterator.
                while n_read <= index:
                    density = next(shells); n_read += 1
                nside_map = self.plane_maps(density, index, maps_path); del density
                maps      = (maps_path, nside_map, self.interp)

            record = (index, out_paths) if kind == 'source' else None

            if n + 1 < len(self.events):
                chi_next = self.events[n + 1][0]
                f    = chi_curr / chi_next * (chi_next - chi_prev) / (chi_curr - chi_prev)
                g    = (chi_next - chi_curr) / chi_next
                step = (f, g)
            else:
                step = None

            with joblib.parallel_backend("loky"):
                jobs = [joblib.delayed(_raytrace_chunk)(a, b, NSIDE, state_path, n == 0, record, maps, step) for a, b in chunks]
                self.JoblibParallel(jobs)

            chi_prev = chi_curr

        out = {'z_source' : self.z_source}
        for o, path in out_paths.items():
            arr = np.array(np.load(path, mmap_mode = 'r'))
            if o == 'beta':
                out['theta'], out['phi'] = arr[:, 0], arr[:, 1]
            else:
                out[o] = arr
            del arr
            os.remove(path)

        os.remove(state_path)
        if os.path.exists(maps_path): os.remove(maps_path)

        return out
