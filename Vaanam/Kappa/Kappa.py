import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import constants as const
from astropy import units as u
import joblib, os, gc
from tqdm import tqdm


from ..utils import MakeTomographicBins, BaseMemmapParallel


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


class MakeKappaShells(BaseMemmapParallel):

    def __init__(self, OmegaM, h, w0, z_bin_edges, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_center) #Get redshift at the central radius of each radial shell

        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        self.kappa_pref_evaluated = kappa_prefactor(self.cosmo_fiducial.H0, self.cosmo_fiducial.Om0, length_unit = 'Mpc')
        
        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)
        
        
    def process(self, density_shells):
        
        shape = density_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells); del density_shells; gc.collect()

        def single_run(i):
            
            tmp_edges       = self.comoving_edges[:i + 2] #Select up to index i and then one more
            dr_array        = tmp_edges[1:] - tmp_edges[:-1]
            comoving_max    = tmp_edges[-1]
            comoving_centre = 0.5*(tmp_edges[:-1] + tmp_edges[1:])
            a_center        = 1/(1 + self.z_center[:i + 1])

            #Lensing efficiency kernel
            comoving_prefactors = dr_array * (comoving_max - comoving_centre) * comoving_centre / (comoving_max * a_center)
            comoving_prefactors *= self.kappa_pref_evaluated
            
            K = 0
            d = np.load(path, mmap_mode = 'r')
            for i in range(dr_array.size):
                K += comoving_prefactors[i]*d[i]

            return i, K

        
        with joblib.parallel_backend("loky"):            
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(shape[0])]

            outputs = self.JoblibParallel(jobs)
            kappa   = [0] * len(outputs)

            for o in outputs: kappa[o[0]] = o[1]
            
            kappa   = np.array(kappa)
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return kappa
    

class MakeKappaBins(MakeTomographicBins):

    def process(self, kappa_shells):

        return super().process(kappa_shells)


class MakeMapFromCat(object):

    def __init__(self, ra, dec, e1, e2, w = None, NSIDE = 1024):

        self.NSIDE = NSIDE
        self.pix = hp.ang2pix(self.NSIDE, ra, dec, lonlat = True)
        
        self.unique_pix, self.idx_rep = np.unique(self.pix, return_inverse=True)
        del ra, dec
        
        self.n_map = np.zeros(hp.nside2npix(self.NSIDE))
        self.n_map[self.unique_pix] += np.bincount(self.idx_rep, weights = w)
        
        if w is None: w = 1
        
        self.w = w
        
        #Only select pixels where we have at least a single galaxy
        #Rest will have zero ellipticity by default
        self.mask_sims = self.n_map != 0.

        self.e1 = e1
        self.e2 = e2


    def process(self, seed, norand = False):
        
        e1_map    = np.zeros(hp.nside2npix(self.NSIDE))
        e2_map    = np.zeros(hp.nside2npix(self.NSIDE))
        
        if norand == True:
            e1, e2 = self.e1, self.e2
        else:
            rot_angle = np.random.default_rng(seed).random(self.e1.size)*2*np.pi
            e1, e2    = self.rotate_ellipticities(self.e1, self.e2, rot_angle)
        
        #Math for getting the weighted shape average per pixel
        e1_map[self.unique_pix] += np.bincount(self.idx_rep, weights = e1 * self.w)
        e2_map[self.unique_pix] += np.bincount(self.idx_rep, weights = e2 * self.w)
        e1_map[self.mask_sims]   = e1_map[self.mask_sims]/(self.n_map[self.mask_sims])
        e2_map[self.mask_sims]   = e2_map[self.mask_sims]/(self.n_map[self.mask_sims])
        
        return e1_map, e2_map
    

    def rotate_ellipticities(self, e1, e2, rot_angle):
        """
        Random rotate ellipticities e1 and e2 over
        angles given in `rot_angle`, which is in
        units of radians
        """
        #Rotate galaxy shapes randomly
        cos = np.cos(rot_angle)
        sin = np.sin(rot_angle)
        e1_new = + e1 * cos + e2 * sin
        e2_new = - e1 * sin + e2 * cos
        return e1_new, e2_new
