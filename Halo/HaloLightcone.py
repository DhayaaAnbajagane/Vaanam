import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
import multiprocessing as mp
from astropy import units as u
import joblib

from ..utils import MakeTomographicBins

class MakeLightcone(object):

    def __init__(self, OmegaM, h, w0, z_bin_edges, Boxsize, njobs = -1):

        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        self.comoving_edges = comoving_edges

        self.Boxsize = Boxsize

        self.njobs = njobs

        #Set up interpolator to quick-convert distance to redshift
        z_hr = np.linspace(0, 200, 100_000)
        d_hr = cosmo_fiducial.comoving_distance(z_hr) #in Mpc
        self.my_z_at_value = interpolate.CubicSpline(d_hr,z_hr)
        del z_hr, d_hr

    def process(self, halo_catalogs):
        
        assert len(self.z_bin_edges) - 1 == len(halo_catalogs), "The number of redshift bins is different from number of halo catalog"
        jobs = [joblib.delayed(self.single_run)(i, halo_catalogs[i]) for i in np.arange(len(halo_catalogs))]

        with joblib.parallel_backend("loky"):
            outputs = joblib.Parallel(n_jobs = self.n_jobs, verbose=10)(jobs)

            final_output = []
            for o in outputs: final_output.append(o)

        return np.concatenate(final_output, axis = 0)


    def single_run(i, h):
        
        #Get minimum and maximum point of shell
        d_min = self.comoving_edges[i].value
        d_max = self.comoving_edges[i + 1].value

        replicas_max = np.ceil(d_max/self.Boxsize).astype(int) #Number of replicas needed

        final_cat_properties = []
        final_cat_redshift = []
        final_cat_RA       = []
        final_cat_DEC      = []

        Total_size = 0
        for x_i in range(-replicas_max, replicas_max):
            for y_i in range(-replicas_max, replicas_max):
                for z_i in range(-replicas_max, replicas_max):

                    #Offset positions to get them in new replica
                    new_x = h['x'] + x_i*self.Boxsize
                    new_y = h['y'] + y_i*self.Boxsize
                    new_z = h['z'] + z_i*self.Boxsize

                    #Select only halos that lie within radial shell
                    r    = np.sqrt(new_x**2 + new_y**2 + new_z**2)
                    mask = (r >= d_min) & (r < d_max)

                    new_x = new_x[mask]
                    new_y = new_y[mask]
                    new_z = new_z[mask]

                    #Define angular positions in lightcone
                    #Using crazy high NSIDE because we are transforming
                    #discrete points, not a map
                    index   = hp.pixelfunc.vec2pix(8192*32, new_x, new_y, new_z)
                    ra, dec = hp.pixelfunc.pix2ang(8192*32, index, lonlat = True) #IF CORR IS NOT CONSISTENT THEN RECHECK THIS PART

                    final_cat_RA.append(ra)
                    final_cat_DEC.append(dec)

                    final_cat_redshift.append(my_z_at_value(r[mask]))

                    final_cat_properties.append(h[mask])

                    Total_size += mask.sum()


        Catalog = np.zeros(Total_size, dtype = h.dtype + [('z','>f'), ('ra','>f'), ('dec','>f')])

        Catalog['z']   = np.concatenate(final_cat_redshift)
        Catalog['ra']  = np.concatenate(final_cat_RA) #in degrees
        Catalog['dec'] = np.concatenate(final_cat_DEC) #in degrees

        final_cat_properties = np.concatenate(final_cat_properties)
        for n in h.dtype.names:
            Catalog[n] = np.concatenate(final_cat_R)[n]

        return Catalog
    

class MakeNumberDensityShells(object):

    def __init__(self, z_bin_edges, NSIDE, njobs = -1):

        self.NSIDE       = NSIDE
        self.z_bin_edges = z_bin_edges
        self.pix_area    = hp.nside2pixarea(self.NSIDE, degrees = True) * (60 * 60) #in arcmin^2


    def process(self, halo_lightcone_catalog):

        
        def single_run(i):

            Mask = (halo_lightcone_catalog['z'] > z_bin_edges[i]) & (halo_lightcone_catalog['z'] < z_bin_edges[i + 1])

            pix = hp.ang2pix(self.NSIDE, ra[Mask], dec[Mask], lonlat = True)
        
            unique_pix, idx_rep = np.unique(pix, return_inverse=True)

            n_map = np.zeros(hp.nside2npix(self.NSIDE))

            n_map[unique_pix]  += np.bincount(idx_rep)
            n_map /= self.pix_area

            return n_map
        

        nshells = len(self.z_bin_edges) - 1
        jobs = [joblib.delayed(single_run)(i) for i in np.arange(nshells)]

        with joblib.parallel_backend("loky"):
            outputs        = joblib.Parallel(n_jobs = self.njobs, verbose=10)(jobs)    
            number_density = np.zeros([nshells, hp.nside2npix(self.NSIDE)], dtype = np.float32)        
            for o in outputs: number_density[o[0], :] = o[1]

        return number_density

class MakeNumberDensityBins(MakeTomographicBins):

    def process(self, number_density_shells):

        return super().process(number_density_shells)