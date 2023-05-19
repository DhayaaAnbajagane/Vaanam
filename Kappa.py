import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
import multiprocessing as mp
from astropy import constants as const
from astropy import units as u
import joblib
from tqdm import tqdm


def kappa_prefactor(H0, om0, length_unit='Mpc'):
    """
    Gives prefactor (3 H_0^2 Om0)/2

    :param H0: Hubble parameter with astropy units
    :param om0: Omega matter
    :param length_unit: for H0 (default Mpc)
    :return: prefactor for lensing

    """

    bit_with_units = H0.to(u.s ** -1)/const.c.to(str(length_unit + '/s'))

    return (3/2 * om0 * bit_with_units * bit_with_units).value

def raytrace_integration(kappa_prefactor, density_shells, a_centre, comoving_edges):
    """
    This function evaluates the Born weak lensing integral

    :param kappa_prefactor: defined as the output of the function kappa_prefactor
    :param density_shells: an 2D array of overdensity healpix maps in radial shells
    :param a_centre: scale factor at comoving centre of shells
    :param comoving_edges: comoving distance to edges of shells
    :return: convergence kappa map
    """

    dr_array = comoving_edges[1:] - comoving_edges[:-1]
    comoving_max = comoving_edges[-1]
    comoving_centre = 0.5*(comoving_edges[:-1] + comoving_edges[1:])

    #Lensing efficiency kernel
    comoving_prefactors = dr_array * (comoving_max - comoving_centre) * comoving_centre / (comoving_max * a_centre)
    comoving_prefactors *= kappa_prefactor
    
    K = 0
    for i in range(density_shells.shape[0]):
        K += comoving_prefactors[i]*density_shells[i]
        
    return K


class MakeKappa(object):

    def __init__(self, OmegaM, h, w0, z_bin_edges, njobs = -1):

        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_edges) #Get redshift at the central radius of each radial shell

        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        self.kappa_pref_evaluated = kappa_prefactor(self.cosmo_fiducial.H0, self.cosmo_fiducial.Om0, length_unit = 'Mpc')
        
        self.njobs = njobs
        
        
    def process(self, density_shells):

        shared_array = mp.RawArray('f', density_shells.size)
        shared_array = np.frombuffer(shared_array, dtype=np.float32).reshape(density_shells.shape)
        shared_array[:] = density_shells[:]; del density_shells
    
    
        def single_run(i):

            m = raytrace_integration(kappa_prefactor = self.kappa_pref_evaluated, 
                                     density_shells = shared_array[:i + 1],
                                     a_centre = 1/(1 + self.z_center[:i+1]),
                                     comoving_edges = self.comoving_edges[:i + 2])

            return i, m

        
        jobs = [joblib.delayed(single_run)(i) for i in np.arange(shared_array.shape[0])]

        with joblib.parallel_backend("loky"):
            outputs = joblib.Parallel(n_jobs = self.njobs, verbose=10)(jobs)
        
        shape = shared_array.shape; del shared_array
        
        kappa_lensing = np.zeros(shape, dtype = np.float32)
        
        for o in outputs:
            kappa_lensing[o[0], :] = o[1]

        return kappa_lensing