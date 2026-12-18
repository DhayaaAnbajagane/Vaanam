"""
Intrinsic-alignment maps from density shells with the nonlinear alignment (NLA) model.

:class:`MakeNLAShells` makes NLA shells from matter-density shells, and
:class:`MakeNLABins` bins them into tomographic source bins.
"""

import numpy as np
from scipy import interpolate, integrate
from astropy.cosmology import Flatw0waCDM
from astropy import units as u
import joblib, os, gc

from ..utils import MakeTomographicBins, BaseMemmapParallel, compute_rho_c1

__all__ = ['MakeNLAShells', 'MakeNLABins']


class MakeNLAShells(BaseMemmapParallel):

    r"""
    Generate curved-sky intrinsic-alignment shells using the nonlinear alignment model.

    The input matter-density shells are multiplied by the redshift-dependent NLA
    response evaluated at the radial location of each shell. Shells are processed
    in parallel using memory-mapped arrays to reduce memory duplication between
    worker processes.

    Parameters
    ----------
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_m`.
    h : float
        Dimensionless Hubble parameter, defined by
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float
        Constant dark-energy equation-of-state parameter.
    wa : float
        Evolution parameter in the CPL dark-energy equation of state,
        :math:`w(a) = w_0 + w_a(1-a)`.
    z_bin_edges : array_like
        Redshift edges of the density shells. For each shell, the NLA kernel is
        evaluated at the redshift corresponding to its inner radial boundary.
    A_ia : float
        Intrinsic-alignment amplitude.
    rho_c1 : float, optional
        NLA normalization factor. When not provided, it is computed from the
        cosmological parameters using :func:`compute_rho_c1`.
    eta : float, optional
        Power-law index controlling the redshift evolution of the intrinsic-
        alignment amplitude.
    z0 : float, optional
        Pivot redshift for the redshift-dependent NLA amplitude.
    lbar : float, optional
        Effective luminosity associated with the source population.
    l0 : float, optional
        Pivot luminosity used in the luminosity-dependent NLA amplitude.
    beta : float, optional
        Power-law index controlling the luminosity dependence of the intrinsic-
        alignment amplitude.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used to store temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Threshold above which arrays are automatically memory mapped by joblib.
    verbose : int, optional
        Verbosity level passed to the parallel executor.

    Attributes
    ----------
    cosmo_fiducial : astropy.cosmology.FlatwCDM
        Fiducial flat constant-:math:`w` cosmology used to convert between
        redshift and comoving distance.
    comoving_edges : ndarray
        Comoving radial positions of the shell edges, in Mpc.
    z_center : ndarray
        Redshifts at which the NLA kernel is evaluated. These correspond to the
        inner radial boundaries of the shells.
    nla_pref_evaluated : ndarray
        Redshift-dependent NLA prefactor evaluated once for each shell.

    Methods
    -------
    process(density_shells)
        Convert matter-density shells into NLA intrinsic-alignment shells.

    Notes
    -----
    For an input density contrast :math:`\delta_i(\hat{n})` in shell ``i``, the
    output is

    .. math::

        I_i(\hat{n}) = F_{\mathrm{NLA}}(z_i)\,\delta_i(\hat{n}),

    where :math:`F_{\mathrm{NLA}}` is computed by :func:`_F_nla`.

    The first axis of ``density_shells`` must correspond to the intervals defined
    by consecutive entries of ``z_bin_edges``.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, A_ia, rho_c1=None, 
                 eta=0.0, z0=0.0, lbar=0.0, l0=1e-9, beta=0.0, 
                 n_jobs=-1, tmp_path=None, max_nbytes=1e9, verbose=10):
        
        r"""
        Initialize the nonlinear-alignment shell generator.

        The constructor defines the fiducial cosmology, converts the redshift-bin
        edges to comoving distances, and precomputes the nonlinear-alignment
        prefactor for each density shell.

        Parameters
        ----------
        OmegaM : float
            Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
        h : float
            Dimensionless Hubble parameter, defined through
            :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
        w0 : float
            Constant dark-energy equation-of-state parameter.
        wa : float
            Evolution parameter in the CPL dark-energy equation of state,
            :math:`w(a) = w_0 + w_a(1-a)`.
        z_bin_edges : array_like
            Redshift edges defining the radial density shells. The number of shells
            is expected to be ``len(z_bin_edges) - 1``.
        A_ia : float
            Amplitude of the nonlinear-alignment model.
        rho_c1 : float, optional
            Normalization factor entering the nonlinear-alignment model. When
            ``None``, it is computed from ``OmegaM``, ``h``, and ``w0`` using
            :func:`compute_rho_c1`.
        eta : float, optional
            Power-law index controlling the redshift evolution of the intrinsic-
            alignment amplitude.
        z0 : float, optional
            Pivot redshift for the redshift-dependent intrinsic-alignment amplitude.
        lbar : float, optional
            Effective luminosity of the source population.
        l0 : float, optional
            Pivot luminosity used to normalize the luminosity dependence.
        beta : float, optional
            Power-law index controlling the luminosity dependence of the intrinsic-
            alignment amplitude.
        n_jobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all available CPUs.
        tmp_path : str, optional
            Directory used to store temporary memory-mapped arrays.
        max_nbytes : int or str, optional
            Size threshold above which arrays are memory mapped by the parallel
            backend.
        verbose : int, optional
            Verbosity level passed to the parallel executor.
        """

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100.0 * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp = interpolate.CubicSpline(d, z)

        #The redshift of the shell is still set to the left edge, which corresponds
        #to the radial surface at which the lightcone is constructed usually
        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        z_center        = reverse_interp(comoving_edges[:-1])

        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        self.OmegaM     = OmegaM
        self.A_ia       = A_ia
        self.rho_c1     = rho_c1
        self.eta        = eta
        self.z0         = z0
        self.lbar       = lbar
        self.l0         = l0
        self.beta       = beta

        if self.rho_c1 is None:
            print("No rho_c1 provided. Auto-computing now using the compute_rho_c1 method")
            self.rho_c1 = compute_rho_c1(OmegaM, h, w0)

        # Precompute the NLA kernel on shell centers
        self.nla_pref_evaluated = _F_nla(
            self.z_center,
            self.OmegaM,
            self.A_ia,
            self.rho_c1,
            eta=self.eta,
            z0=self.z0,
            lbar=self.lbar,
            l0=self.l0,
            beta=self.beta,
        )

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    def process(self, density_shells):
        r"""
        Convert matter-density shells into nonlinear-alignment shells.

        Each input shell is multiplied by the precomputed nonlinear-alignment
        prefactor evaluated at the corresponding shell redshift. Shells are processed
        independently in parallel using a temporary memory-mapped array to avoid
        duplicating the full input array across worker processes.

        Parameters
        ----------
        density_shells : array_like
            Matter-density shells with shape ``(n_shells, ...)``. The first axis must
            correspond to the shell ordering used to construct
            ``self.nla_pref_evaluated``.

        Returns
        -------
        nla : numpy.ndarray
            Nonlinear-alignment shells with the same shape as ``density_shells``.
        """

        shape = density_shells.shape
        path = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells)
        del density_shells
        gc.collect()

        def single_run(i):
            d = np.load(path, mmap_mode='r')
            I = self.nla_pref_evaluated[i] * d[i]
            return i, I

        with joblib.parallel_backend("loky"):
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(shape[0])]
            outputs = self.JoblibParallel(jobs)
            nla = [0] * len(outputs)
            for o in outputs: nla[o[0]] = o[1]
            nla = np.array(nla)

            del outputs
            gc.collect()

        os.remove(path)

        return nla
    
class MakeNLABins(MakeTomographicBins):
    """
    Bin the NLA shells into tomographic source bins using the same
    machinery as the MakeTomographicBins base class.
    """
    def process(self, nla_shells):
        """
        Form tomographic NLA maps by weighting and summing NLA shells.

        Parameters
        ----------
        nla_shells : array_like
            NLA shells from :meth:`MakeNLAShells.process`, with shape
            ``(n_shells, n_pixels)``.

        Returns
        -------
        nla_bins : numpy.ndarray
            Tomographic NLA maps with shape ``(n_tomographic_bins, n_pixels_out)``.
            See :meth:`MakeTomographicBins.process` for details.
        """
        return super().process(nla_shells)


class MakeTATT(object):
    """
    Placeholder for the tidal alignment and tidal torquing (TATT) model.

    The model is not implemented yet, and creating an instance raises
    :class:`NotImplementedError`. Use :class:`MakeNLAShells` for intrinsic
    alignments.
    """

    def __init__(self):

        raise NotImplementedError("This model does not exist.")
    


def _E_sq(z, om0): return om0 * (1 + z) ** 3 + 1 - om0
def _f_integrand(z, om0): return (z + 1) / (_E_sq(z, om0)) ** 1.5

def _D_single(z, om0):
    first_integral  = integrate.quad(_f_integrand, z, np.inf, args=(om0))[0]
    second_integral = integrate.quad(_f_integrand, 0, np.inf, args=(om0))[0]
    return (_E_sq(z, om0) ** 0.5) * first_integral / second_integral


def _D_1(z, om0):
    if isinstance(z, (float, int)):
        D_values = _D_single(z, om0)
    elif isinstance(z, (np.ndarray, list)):
        D_values = np.array([_D_single(z[i], om0) for i in range(len(z))])
    else:
        raise ValueError("The input z must be a float, int, array, or list")
    
    return D_values


def _F_nla(z, om0, A_ia, rho_c1, eta=0.0, z0=0.0, lbar=0.0, l0=1e-9, beta=0.0):
    """
    NLA intrinsic alignment amplitude

    Parameters
    ----------
    z : float or array-like
        Redshift value.
    om0 : float
        Matter density.
    A_ia : float
        Amplitude parameter.
    rho_c1 : float
        rho_crit x C1.
    eta : float, optional
        Redshift dependence.
    z0 : float, optional
        Arbitrary redshift pivot parameter.
    lbar : float, optional
        Average luminosity of source galaxy population.
    l0 : float, optional
        Arbitrary luminosity pivot parameter.
    beta : float, optional
        Luminosity dependence.

    Returns
    -------
    float or ndarray
        NLA F(z) amplitude.
    """
    prefactor = -A_ia * rho_c1 * om0
    inverse_linear_growth = 1.0 / _D_1(z, om0)
    redshift_dependence = ((1 + z) / (1 + z0)) ** eta
    luminosity_dependence = (lbar / l0) ** beta
    return prefactor * inverse_linear_growth * redshift_dependence * luminosity_dependence
