import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
import healpy as hp
from astropy import units as u
import joblib
import warnings

class MakeLightconeShell(object):

    def __init__(self, OmegaM, h, w0, z_min, z_max, Boxsize, NSIDE, njobs = -1):

        self.cosmo_fiducial = FlatwCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = [z_min, z_max]
        self.NSIDE          = NSIDE

        comoving_edges      = self.cosmo_fiducial.comoving_distance(self.z_bin_edges).value
        self.comoving_edges = comoving_edges

        self.Boxsize = Boxsize
        self.njobs   = njobs


    def process(self, pos):
        
        replicas_max = np.ceil(self.comoving_edges[1]/self.Boxsize).astype(int) #Number of replicas needed

        inds = []
        for x_i in range(-replicas_max, replicas_max):
            for y_i in range(-replicas_max, replicas_max):
                for z_i in range(-replicas_max, replicas_max):

                    inds.append([x_i, y_i, z_i])

        
        with joblib.parallel_backend("loky"):
            jobs    = [joblib.delayed(self.single_run)(i, pos, *inds[i]) for i in np.arange(len(inds))]
            outputs = joblib.Parallel(n_jobs = self.njobs, verbose=10)(jobs)

            Ncounts = 0
            for o in outputs: Ncounts += np.bincount(o, minlength = hp.nside2npix(self.NSIDE))

        return Ncounts


    def single_run(self, pos, x_i, y_i, z_i):
        
        d_min = self.comoving_edges[0]
        d_max = self.comoving_edges[1]

        #Offset positions to get them in new replica
        new_x = pos[:, 0] + x_i*self.Boxsize
        new_y = pos[:, 1] + y_i*self.Boxsize
        new_z = pos[:, 2] + z_i*self.Boxsize

        #Select only halos that lie within radial shell
        r     = np.sqrt(new_x**2 + new_y**2 + new_z**2)
        mask  = (r >= d_min) & (r < d_max)

        new_x = new_x[mask]
        new_y = new_y[mask]
        new_z = new_z[mask]

        del r, mask

        hpix = hp.pixelfunc.vec2pix(self.NSIDE, np.array([new_x, new_y, new_z]).T, nest = False)

        return hpix