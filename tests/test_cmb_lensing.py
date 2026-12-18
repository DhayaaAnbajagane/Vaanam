"""Tests for the CMB-lensing modules: ``Kappa/ShellExtension.py``, ``Kappa/RayTracing.py``,
``CMB/Lensing.py``, ``utils/lognormal.py`` and ``utils/shellspectra.py``.

Test index:
    test_lognormal_cl_roundtrip: Gaussian <-> lognormal spectrum transforms invert each other.
    test_kappamap_matches_kappashells: the streaming Born map equals the last MakeKappaShells shell.
    test_raytrace_zero_density: empty lens planes leave rays undeflected and kappa = 0.
    test_raytrace_single_plane_is_born: with one lens plane, ray tracing is exactly Born and omega = 0.
    test_raytrace_multiplane_close_to_born: several weak planes stay close to Born.
    test_conditional_sampler_spectra: conditionally sampled shells reproduce the target auto- and
    cross-spectra with the simulated (base) shells.
    test_lensed_cmb_rigid_rotation: a rigid rotation written as a remapping matches healpy's rotation,
    for the Taylor and bilinear remaps.
    test_lensed_cmb_taylor_no_deflection_is_exact: rays at pixel centres return the unlensed maps.
    test_shell_cls_ccl_adjacent_correlation: the CCL helper gives non-zero cross-spectra of adjacent
    shells (zero in Limber). Skipped without pyccl >= 3.
    test_derivative_maps_match_normal_coordinate_derivatives: covariant derivatives of rank 1-5 from
    spin transforms match a polynomial fit in geodesic normal coordinates.
    test_raytrace_taylor_has_no_interpolation_smoothing: with rays off the lens-map pixel centres,
    the Taylor interpolation recovers Born to 2 per cent, against ~15 per cent for bilinear.
"""

import numpy as np
import healpy as hp
import pytest

import Vaanam as vnm
from Vaanam.utils import lognormal_gaussian_cl, gaussian_lognormal_cl, banded_cls_from_function
from Vaanam.Kappa.RayTracing import _local_frame


OM, H = 0.3, 0.7


def _lognormal_shells(nside, n_shells, amp = 5e-3, seed = 0, lmax = None):
    """Independent lognormal shells with a smooth spectrum, band-limited at lmax (default 2 * nside)."""

    lmax = 2 * nside if lmax is None else lmax
    ell  = np.arange(lmax + 1)
    clg  = amp * (ell + 1.)**-1.0 * np.exp(-(ell / nside)**2); clg[0] = 0
    sig2 = np.sum((2 * ell + 1) / (4 * np.pi) * clg)
    out  = []
    for i in range(n_shells):
        np.random.seed(seed + i)
        d = np.expm1(hp.synfast(clg, nside, lmax = lmax) - sig2 / 2)
        out.append(hp.alm2map(hp.map2alm(d, lmax = lmax, iter = 0, use_pixel_weights = True), nside, lmax = lmax)) #band-limit
    return np.array(out)


def test_lognormal_cl_roundtrip():
    ell = np.arange(200)
    cl  = 2e-4 * (ell + 1.)**-1.2; cl[0] = 0
    back = gaussian_lognormal_cl(lognormal_gaussian_cl(cl))
    assert np.allclose(back[2:], cl[2:], rtol = 1e-5)


def test_kappamap_matches_kappashells(tmp_path):
    z_edges = np.linspace(0, 1.0, 6)
    dens    = _lognormal_shells(32, 5)
    born    = vnm.Kappa.MakeKappaShells(OM, H, -1, 0, z_edges, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0).process(dens.copy())
    kmap    = vnm.Kappa.MakeKappaMap(OM, H, -1, 0, z_edges, z_source = z_edges[-1]).process(iter(dens))
    assert np.allclose(kmap, born[-1])


def test_raytrace_zero_density(tmp_path):
    nside   = 32
    z_edges = np.linspace(0, 1.0, 4)
    RT = vnm.Kappa.MakeRayTracedShells(OM, H, -1, 0, z_edges, nside, z_sources = [1100], outputs = ('kappa', 'beta', 'rotation'),
                                       n_jobs = 2, tmp_path = str(tmp_path), verbose = 0)
    out = RT.process(np.zeros((3, hp.nside2npix(nside))))
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    assert out['kappa'].shape == (4, hp.nside2npix(nside))
    assert np.allclose(out['kappa'], 0)
    assert np.allclose(out['theta'], th) and np.allclose(out['rotation'], 0)


def test_raytrace_single_plane_is_born(tmp_path):
    nside   = 32
    z_edges = np.linspace(0, 1.0, 6)
    dens    = np.zeros((5, hp.nside2npix(nside)))
    dens[1] = _lognormal_shells(nside, 1, lmax = nside)[0]   #pixel-weight quadrature is exact up to l = nside
    born = vnm.Kappa.MakeKappaShells(OM, H, -1, 0, z_edges, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0).process(dens.copy())
    RT   = vnm.Kappa.MakeRayTracedShells(OM, H, -1, 0, z_edges, nside, lmax = 2 * nside, source_shells = [1, 4], outputs = ('kappa', 'omega'),
                                         n_jobs = 2, tmp_path = str(tmp_path), verbose = 0)
    out  = RT.process(dens)
    assert np.allclose(out['kappa'][0], born[1], rtol = 0, atol = 1e-3 * born[1].std())
    assert np.allclose(out['kappa'][1], born[4], rtol = 0, atol = 1e-3 * born[4].std())
    assert np.max(np.abs(out['omega'])) < 1e-14


def test_raytrace_multiplane_close_to_born(tmp_path):
    nside   = 32
    z_edges = np.linspace(0, 1.5, 8)
    dens    = _lognormal_shells(nside, 7, amp = 0.03)
    born = vnm.Kappa.MakeKappaShells(OM, H, -1, 0, z_edges, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0).process(dens.copy())[-1]
    RT   = vnm.Kappa.MakeRayTracedShells(OM, H, -1, 0, z_edges, nside, lmax = 2 * nside, source_shells = [6], interp = 'ngp', outputs = ('kappa', 'omega'),
                                         n_jobs = 2, tmp_path = str(tmp_path), verbose = 0)
    out  = RT.process(dens)
    k    = out['kappa'][0]
    assert np.corrcoef(k, born)[0, 1] > 0.995
    assert abs(k.std() / born.std() - 1) < 0.01
    assert out['omega'][0].std() < 0.01 * k.std()


def test_conditional_sampler_spectra(tmp_path):
    nside, lmax = 32, 95
    ell  = np.arange(lmax + 1)
    n_base, ns = 3, 6
    z_edges = np.linspace(1.0, 2.2, ns + 1)
    A = np.linspace(0.2, 0.1, ns)
    c = 1e-3 * (ell + 5.)**-1.0; c[0] = 0
    r = 0.8 * np.exp(-ell / 30.)
    clg = lambda i, j: np.sqrt(A[i] * A[j]) * c * r**abs(i - j)
    cl  = lambda i, j: gaussian_lognormal_cl(clg(i, j))
    cls = banded_cls_from_function(cl, ns, 5, lmax)

    L, M  = hp.Alm.getlm(lmax)
    meas  = {k : 0 for k in [(3, 3), (5, 5), (3, 2), (4, 3)]}
    nreal = 8
    for s in range(nreal):
        rng = np.random.default_rng(1000 + s) #independent of the sampler's seed
        def white():
            n = (rng.standard_normal(L.size) + 1j * rng.standard_normal(L.size)) / np.sqrt(2)
            n[M == 0] = np.sqrt(2) * n[M == 0].real
            return n
        a = [np.sqrt(A[0] * c)[L] * white()]
        for i in range(1, n_base):
            a.append(np.sqrt(A[i] / A[i - 1]) * r[L] * a[-1] + np.sqrt(A[i] * c * (1 - r**2))[L] * white())
        base = np.array([np.expm1(hp.alm2map(a[i], nside, lmax = lmax) - np.sum((2 * ell[1:] + 1) / (4 * np.pi) * clg(i, i)[1:]) / 2)
                         for i in range(n_base)])
        S   = vnm.Kappa.ConditionalLognormalShells(cls, z_edges, n_base, OM, H, corr_length = 600., pixwin = False, seed = s)
        allsh = np.concatenate([base, S.process(base)])
        for (i, j) in meas:
            meas[(i, j)] = meas[(i, j)] + hp.anafast(allsh[i], allsh[j], lmax = lmax, iter = 0, use_pixel_weights = True) / nreal

    for (i, j), m in meas.items():
        ratio = np.sum(m[2:40]) / np.sum(cl(i, j)[2:40])
        assert abs(ratio - 1) < 0.08, f"shells {(i, j)}: measured/target = {ratio}"


def test_lensed_cmb_rigid_rotation(tmp_path):
    """A rigid rotation of the sky, written as a remapping, must match healpy's exact rotation."""
    nside = 32
    npix  = hp.nside2npix(nside); lmax = 2 * nside
    ell   = np.arange(lmax + 1)
    cl    = np.zeros((4, lmax + 1))
    cl[0] = 1e3 / (ell + 10.)**2; cl[1] = 30 / (ell + 10.)**2; cl[2] = 10 / (ell + 10.)**2; cl[3] = 0.5 * np.sqrt(cl[0] * cl[1])

    a  = 0.3
    Mx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    v0 = hp.ang2vec(*hp.pix2ang(nside, np.arange(npix)))
    vb = v0 @ Mx.T
    thb, phb = hp.vec2ang(vb)
    e_t0, _  = _local_frame(v0)
    e_tb, e_pb = _local_frame(vb)
    push = e_t0 @ Mx.T
    rho  = np.arctan2(np.sum(push * e_pb, 1), np.sum(push * e_tb, 1))

    #Full power up to the band limit l = 2 NSIDE; Taylor works at the output resolution, bilinear on an 8x finer grid
    for kw, tol in [(dict(interp = 'taylor'), 1e-2), (dict(interp = 'bilinear', upsample = 8), 1e-2)]:
        Lcmb   = vnm.CMB.MakeLensedCMB(cls = cl, seed = 1, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0, **kw)
        lensed = Lcmb.process(thb, phb, rho)
        alm    = [x.copy() for x in Lcmb.alms]
        hp.rotate_alm(alm, -np.pi / 2, a, np.pi / 2)
        exact  = hp.alm2map(alm, nside, lmax = Lcmb.lmax, pol = True)

        for i in range(3):
            assert (lensed[i] - exact[i]).std() / exact[i].std() < tol, (kw, i)


def test_lensed_cmb_taylor_no_deflection_is_exact(tmp_path):
    """With rays at pixel centres the Taylor remap returns the unlensed maps."""
    nside = 32; lmax = 3 * nside - 1
    ell   = np.arange(lmax + 1)
    cl    = np.zeros((4, lmax + 1)); cl[0] = 1e3 / (ell + 10.)**2; cl[1] = 30 / (ell + 10.)**2; cl[2] = 10 / (ell + 10.)**2
    L     = vnm.CMB.MakeLensedCMB(cls = cl, seed = 2, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0)
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    lensed = L.process(th, ph, np.zeros_like(th))
    exact  = L.unlensed(nside)
    for i in range(3):
        assert np.max(np.abs(lensed[i] - exact[i])) < 1e-5 * exact[i].std()


def test_shell_cls_ccl_adjacent_correlation():
    ccl = pytest.importorskip("pyccl")
    if int(ccl.__version__.split('.')[0]) < 3: pytest.skip("needs pyccl >= 3")
    cosmo = ccl.Cosmology(Omega_c = 0.25, Omega_b = 0.05, h = 0.7, n_s = 0.96, sigma8 = 0.8,
                          transfer_function = 'eisenstein_hu', matter_power_spectrum = 'halofit')
    z_edges = np.array([2.0, 2.06, 2.12, 2.18])
    cls = vnm.utils.shell_cls_ccl(cosmo, z_edges, lmax = 200, n_band = 2, n_jobs = 2)
    rho = cls[1, 1] / np.sqrt(cls[1, 0] * cls[0, 0])
    assert np.all(cls[:, 0, 2:] > 0)
    assert 0.05 < rho[30] < 0.5     #adjacent shells are correlated on large scales
    assert np.all(np.abs(rho[2:]) < 1)


def test_derivative_maps_match_normal_coordinate_derivatives():
    """Symmetrised covariant derivatives from spin transforms vs a polynomial fit in geodesic normal coordinates."""
    from math import factorial
    try:
        from scipy.special import sph_harm_y                 #scipy >= 1.15: (l, m, polar, azimuth)
        Ylm = lambda m, l, ph, th: sph_harm_y(l, m, th, ph)
    except ImportError:
        from scipy.special import sph_harm as Ylm           #older scipy: (m, l, azimuth, polar)
    from Vaanam.Kappa.RayTracing import derivative_maps, _local_frame

    lmax, nside = 5, 8
    rng  = np.random.default_rng(3)
    L, M = hp.Alm.getlm(lmax)
    psi  = rng.standard_normal(L.size) + 1j * rng.standard_normal(L.size); psi[M == 0] = psi[M == 0].real; psi[L == 0] = 0

    def psi_at(th, ph):
        out = 0
        for i in range(L.size):
            t = psi[i] * Ylm(M[i], L[i], ph, th)
            out = out + (t.real if M[i] == 0 else 2 * t.real)
        return out

    g    = np.linspace(-0.04, 0.04, 13); X, Y = [a.ravel() for a in np.meshgrid(g, g)]
    deg  = 9; terms = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    A    = np.stack([X**i * Y**j for i, j in terms], 1)
    for pix in [50, 400]:
        p = np.array(hp.pix2vec(nside, pix)); et, ep = [e[0] for e in _local_frame(p[None])]
        s = np.hypot(X, Y); t = (X[:, None] * et + Y[:, None] * ep) / np.where(s > 0, s, 1)[:, None]
        v = np.cos(s)[:, None] * p + np.sin(s)[:, None] * t
        c = np.linalg.lstsq(A, psi_at(*hp.vec2ang(v)), rcond = None)[0]
        D = {tm: c[k] * factorial(tm[0]) * factorial(tm[1]) for k, tm in enumerate(terms)}
        for rank in [1, 2, 3, 4, 5]:
            T   = derivative_maps(psi, nside, lmax, rank)[:, pix]
            ref = np.array([D[(rank - k, k)] for k in range(rank + 1)])
            assert np.allclose(T, ref, rtol = 0, atol = 1e-4 * np.abs(ref).max())


def test_raytrace_taylor_has_no_interpolation_smoothing(tmp_path):
    """One lens plane, rays on a grid twice as fine as the lens maps: the Born convergence is exact at every ray."""
    nside, nside_maps, lmax = 64, 32, 64
    z_edges = np.array([0.0, 0.5, 1.0])
    dens    = np.zeros((2, hp.nside2npix(nside)))
    dens[0] = _lognormal_shells(nside, 1, amp = 0.03)[0]
    dens[0] = hp.alm2map(hp.map2alm(dens[0], lmax = lmax, iter = 0, use_pixel_weights = True), nside, lmax = lmax)
    born = vnm.Kappa.MakeKappaShells(OM, H, -1, 0, z_edges, n_jobs = 2, tmp_path = str(tmp_path), verbose = 0).process(dens.copy())[1]

    err = {}
    for interp, order in [('taylor', 2), ('bilinear', 0)]:
        RT  = vnm.Kappa.MakeRayTracedShells(OM, H, -1, 0, z_edges, nside, lmax = lmax, nside_maps = nside_maps, interp = interp,
                                            interp_order = order, source_shells = [1], n_jobs = 2, tmp_path = str(tmp_path), verbose = 0)
        err[interp] = np.std(RT.process(dens)['kappa'][0] - born) / np.std(born)

    #Residuals are at the band limit, l = 2 * nside_maps; bilinear interpolation is ~10x worse
    assert err['taylor'] < 0.02
    assert err['taylor'] < 0.15 * err['bilinear']
