import numpy as np
import healpy as hp
from scipy import interpolate, integrate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc

from ..utils import MakeTomographicBins, BaseMemmapParallel, compute_rho_c1

__all__ = ['MakeNLAShells', 'MakeNLABins']


class MakeNLAShells(BaseMemmapParallel):

    def __init__(self, OmegaM, h, w0, z_bin_edges, A_ia, rho_c1=None, 
                 eta=0.0, z0=0.0, lbar=0.0, l0=1e-9, beta=0.0, 
                 n_jobs=-1, tmp_path=None, max_nbytes=1e9, verbose=10):

        self.cosmo_fiducial = FlatwCDM(H0 = h * 100.0 * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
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
    machinery as your MakeTomographicBins base class.
    """

    def process(self, nla_shells):
        return super().process(nla_shells)


class MakeTATT(object):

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
