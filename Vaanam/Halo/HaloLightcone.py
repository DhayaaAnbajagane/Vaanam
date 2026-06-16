import numpy as np
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
import healpy as hp
from astropy import units as u
import joblib
import warnings

from ..utils import MakeTomographicBins

__all__ = ['MakeLightcone', 'MakeNumberDensityShells', 'MakeNumberDensityBins']

class MakeLightcone(object):

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, Boxsize, n_jobs = -1):

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = z_bin_edges

        comoving_edges      = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        self.comoving_edges = comoving_edges

        self.Boxsize = Boxsize
        self.n_jobs  = n_jobs


    def process(self, halo_catalogs):
        
        assert len(self.z_bin_edges) - 1 == len(halo_catalogs), "The number of redshift bins is different from number of halo catalog"
        
        with joblib.parallel_backend("loky"):

            #Random ordering to balance the load across processes better
            nshells = len(halo_catalogs)
            jobs    = [joblib.delayed(self.single_run)(halo_catalogs[i], self.z_bin_edges[i], self.z_bin_edges[i+1])
                       for i in np.random.choice(nshells, nshells, replace = False)]
            
            outputs = joblib.Parallel(n_jobs = self.n_jobs, verbose=10)(jobs)

            final_output = []
            for o in outputs: final_output.append(o)

        return np.concatenate(final_output, axis = 0)


    def single_run(self, h, z_min, z_max):
        
        assert z_min < z_max, f"The z_min ({z_min}) cannot be less than or equal to z_max ({z_max})."

        #Get minimum and maximum point of shell
        d_min = self.cosmo_fiducial.comoving_distance(z_min).value
        d_max = self.cosmo_fiducial.comoving_distance(z_max).value

        #Set up interpolator to quick-convert distance to redshift
        #Purposefully written to be unrealistically broad in redshift
        #Need to do this within each process, for some reason
        z_hr = np.linspace(0, 30, 1000)
        d_hr = self.cosmo_fiducial.comoving_distance(z_hr) #in Mpc
        my_z_at_value = interpolate.CubicSpline(d_hr,z_hr)
        del z_hr, d_hr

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
                    r     = np.sqrt(new_x**2 + new_y**2 + new_z**2)
                    mask  = (r >= d_min) & (r < d_max)

                    new_x = new_x[mask]
                    new_y = new_y[mask]
                    new_z = new_z[mask]

                    ra, dec = hp.pixelfunc.vec2ang(np.array([new_x, new_y, new_z]).T, lonlat = True)

                    #eps to prevent errors in healpy operations when we set 
                    #angles to be exactly dec = -90, 90. This offset we do is 0.00003 arcsec
                    #so it is totally negligible for actual data!
                    if len(dec) > 0:
                        eps = 1e-8
                        dec = np.clip(dec, -90 + eps, 90 - eps)

                    final_cat_RA.append(ra)
                    final_cat_DEC.append(dec)
                    final_cat_redshift.append(my_z_at_value(r[mask]))

                    final_cat_properties.append(h[mask])

                    Total_size += mask.sum()

        
        dtype   = [f for f in h.dtype.descr if f[0] not in ['x', 'y', 'z']] + [('z', np.float64), ('ra', np.float64), ('dec', np.float64)]
        Catalog = np.zeros(Total_size, dtype = dtype)

        if Total_size > 0:
            Catalog['z']   = np.concatenate(final_cat_redshift)
            Catalog['ra']  = np.concatenate(final_cat_RA) #in degrees
            Catalog['dec'] = np.concatenate(final_cat_DEC) #in degrees

            final_cat_properties = np.concatenate(final_cat_properties)
            for n in h.dtype.names:
                if n in ['x', 'y', 'z']: continue #We no longer keep x, y, z
                Catalog[n] = final_cat_properties[n]
        else:
            #Sometimes we can get no halos in lightcone (at high redshift
            #for example). This just checks and handles the edge case
            pass

        return Catalog
    

class MakeNumberDensityShells(object):

    def __init__(self, z_bin_edges, NSIDE, n_jobs = -1):

        self.NSIDE       = NSIDE
        self.z_bin_edges = z_bin_edges
        self.pix_area    = hp.nside2pixarea(self.NSIDE, degrees = True) * (60 * 60) #in arcmin^2
        self.n_jobs      = n_jobs

        assert np.all(np.diff(z_bin_edges) > 0), "z_bin_edges must be in ascending order and/or cannot have repeated entries"
        assert (n_jobs == -1) | (n_jobs > 0),    "n_jobs must be -1 or positive"


    def single_run(self, h, z_min, z_max):

        Mask = (h['z'] > z_min) & (h['z'] < z_max)
        pix  = hp.ang2pix(self.NSIDE, h['ra'][Mask], h['dec'][Mask], lonlat = True)
    
        unique_pix, idx_rep = np.unique(pix, return_inverse=True)

        n_map = np.zeros(hp.nside2npix(self.NSIDE))

        n_map[unique_pix]  += np.bincount(idx_rep)
        n_map /= self.pix_area

        return n_map

    def process(self, halo_lightcone_catalog):

        
        def single_run(i):

            assert self.z_bin_edges[i] < self.z_bin_edges[i+1], f"z_min > z_max somehow ({self.z_bin_edges[i]} > {self.z_bin_edges[i+1]})"

            h    = halo_lightcone_catalog #Simple alias
            Mask = (h['z'] > self.z_bin_edges[i]) & (h['z'] < self.z_bin_edges[i + 1])

            pix = hp.ang2pix(self.NSIDE, h['ra'][Mask], h['dec'][Mask], lonlat = True)
        
            unique_pix, idx_rep = np.unique(pix, return_inverse=True)

            n_map = np.zeros(hp.nside2npix(self.NSIDE))

            n_map[unique_pix]  += np.bincount(idx_rep)
            n_map /= self.pix_area

            return i, n_map
        
        #Assign jobs in random order of shells, to balance the load better
        nshells = len(self.z_bin_edges) - 1
        jobs = [joblib.delayed(single_run)(i) for i in np.random.choice(nshells, nshells, replace = False)]

        with joblib.parallel_backend("loky"):
            outputs        = joblib.Parallel(n_jobs = self.n_jobs, verbose=10)(jobs)    
            number_density = np.zeros([nshells, hp.nside2npix(self.NSIDE)], dtype = np.float32)        
            for o in outputs: number_density[o[0], :] = o[1]

        return number_density


class MakeNumberDensityBins(MakeTomographicBins):

    def process(self, number_density_shells):

        return super().process(number_density_shells)