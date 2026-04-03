import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc

from .Base import BaseMemmapParallel

__all__ = ['TransferFunc', 'TransferMap']

class TransferFunc:

    def __init__(self, ell, z, T_ell):
        
        self.interp  = interpolate.RegularGridInterpolator((z, ell), T_ell, bounds_error = False, fill_value = 0)
        self.z_range = np.array([np.min(z), np.max(z)])
        self.l_range = np.array([np.min(ell), np.max(ell)])

    def eval(self, ell, z_min, z_max):

        ell  = np.atleast_1d(ell)
        z_in = np.linspace(z_min, z_max, 100)
        pts  = np.stack(np.meshgrid(z_in, ell, indexing='ij'), axis=-1).reshape(-1, 2)
        Tell = self.interp(pts).reshape(z_in.size, ell.size)
        Tell = np.trapz(Tell, z_in, axis = 0) / (z_max - z_min)

        return Tell
        

class TransferMap(BaseMemmapParallel):

    def __init__(self, TransferFunc, OmegaM, h, w0, z_bin_edges, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):    
        
        self.T_ell = TransferFunc
        
        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_center) #Get redshift at the central radius of each radial shell

        self.delta_chi      = np.diff(comoving_edges)
        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    def process(self, X):
        
        shape = X.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        lmax  = 3 * hp.npix2nside(X.shape[1]) - 1
        ells  = np.arange(lmax + 1)

        np.save(path, X); del X; gc.collect()

        def single_run(i):
            X = np.load(path, mmap_mode = 'r')
            t = self.T_ell.eval(ells, self.z_bin_edges[i], self.z_bin_edges[i+1]) * self.delta_chi[i]
            X = hp.map2alm(X[i], use_pixel_weights = True)
            hp.almxfl(X, t, inplace = True)
            X = hp.alm2map(X, hp.npix2nside(shape[1]), inplace = False, pixwin = False)

            return i, X

        
        with joblib.parallel_backend("loky"):            
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(shape[0])]

            outputs = self.JoblibParallel(jobs)
            field   = 0.0

            for o in outputs: field += o[1]
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return field
    