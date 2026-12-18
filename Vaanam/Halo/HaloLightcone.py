"""
Halo lightcones built from periodic simulation boxes, and their number-density maps.

:class:`MakeLightcone` replicates halo catalogs to build a curved-sky lightcone,
:class:`MakeNumberDensityShells` pixelizes it into redshift shells, and
:class:`MakeNumberDensityBins` combines those shells into tomographic bins.
"""

import numpy as np
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
import healpy as hp
from astropy import units as u
import joblib

from ..utils import MakeTomographicBins

__all__ = ['MakeLightcone', 'MakeNumberDensityShells', 'MakeNumberDensityBins']

class MakeLightcone(object):
    r"""
    Construct a curved-sky halo lightcone from periodic simulation boxes.

    Halo catalogs associated with consecutive redshift shells are periodically
    replicated in three dimensions. Replicas intersecting each radial shell
    are selected and converted from Cartesian coordinates to sky position and
    cosmological redshift.

    Parameters
    ----------
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    h : float
        Dimensionless Hubble parameter, defined through
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float
        Present-day dark-energy equation-of-state parameter.
    wa : float
        Evolution parameter in the CPL dark-energy equation of state,
        :math:`w(a)=w_0+w_a(1-a)`.
    z_bin_edges : array_like
        Redshift edges defining the radial lightcone shells.
    Boxsize : float
        Side length of the periodic simulation box, in Mpc.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.

    Notes
    -----
    Each input halo catalog must be a structured array containing Cartesian
    position fields named ``'x'``, ``'y'``, and ``'z'`` in Mpc. The output
    replaces these positions with cosmological redshift and equatorial
    coordinates named ``'z'``, ``'ra'``, and ``'dec'``.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, Boxsize, n_jobs = -1):
        r"""
        Initialize the lightcone geometry and fiducial cosmology.

        Parameters
        ----------
        OmegaM : float
            Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
        h : float
            Dimensionless Hubble parameter.
        w0 : float
            Present-day dark-energy equation-of-state parameter.
        wa : float
            Evolution parameter of the CPL dark-energy equation of state.
        z_bin_edges : array_like
            Redshift edges of the radial lightcone shells.
        Boxsize : float
            Side length of the periodic simulation box, in Mpc.
        n_jobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all available
            CPUs.
        """

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = z_bin_edges

        comoving_edges      = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        self.comoving_edges = comoving_edges

        self.Boxsize = Boxsize
        self.n_jobs  = n_jobs


    def process(self, halo_catalogs):
        r"""
        Assemble halo catalogs from all radial shells into one lightcone.

        Parameters
        ----------
        halo_catalogs : sequence of numpy.ndarray
            Structured halo catalogs for consecutive intervals in
            ``self.z_bin_edges``. Each catalog must contain Cartesian fields
            ``'x'``, ``'y'``, and ``'z'`` in Mpc.

        Returns
        -------
        numpy.ndarray
            Concatenated structured lightcone catalog. Cartesian positions are
            replaced by redshift ``'z'`` and angular coordinates ``'ra'`` and
            ``'dec'`` in degrees. All other input fields are retained.

        Notes
        -----
        Shells are processed in a randomized order for load balancing, so the
        returned catalog is not guaranteed to be sorted by redshift.
        """
        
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
        r"""
        Construct the lightcone contribution from one radial shell.

        Parameters
        ----------
        h : numpy.ndarray
            Structured halo catalog containing Cartesian fields ``'x'``,
            ``'y'``, and ``'z'`` in Mpc.
        z_min : float
            Lower redshift boundary of the shell.
        z_max : float
            Upper redshift boundary of the shell.

        Returns
        -------
        Catalog : numpy.ndarray
            Structured catalog of all periodically replicated halos lying in
            the requested shell. The Cartesian coordinates are replaced by
            redshift, right ascension, and declination.

        Notes
        -----
        The periodic box is replicated far enough along each Cartesian axis to
        enclose the outer comoving radius of the shell. Halos are selected
        using :math:`\chi(z_{\min}) \leq r < \chi(z_{\max})`.
        """
        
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
    r"""
    Pixelize a halo lightcone into redshift-resolved number-density maps.

    Halos are assigned to HEALPix pixels in each redshift shell and converted
    to an angular number density in units of objects per square arcminute.

    Parameters
    ----------
    z_bin_edges : array_like
        Strictly increasing redshift edges defining the output shells.
    NSIDE : int
        HEALPix resolution parameter of the output maps.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    """

    def __init__(self, z_bin_edges, NSIDE, n_jobs = -1):
        r"""
        Initialize the redshift binning and HEALPix geometry.

        Parameters
        ----------
        z_bin_edges : array_like
            Strictly increasing redshift edges defining the output shells.
        NSIDE : int
            HEALPix resolution parameter.
        n_jobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all available
            CPUs.
        """

        self.NSIDE       = NSIDE
        self.z_bin_edges = z_bin_edges
        self.pix_area    = hp.nside2pixarea(self.NSIDE, degrees = True) * (60 * 60) #in arcmin^2
        self.n_jobs      = n_jobs

        assert np.all(np.diff(z_bin_edges) > 0), "z_bin_edges must be in ascending order and/or cannot have repeated entries"
        assert (n_jobs == -1) | (n_jobs > 0),    "n_jobs must be -1 or positive"


    def single_run(self, h, z_min, z_max):
        r"""
        Create one angular number-density map from a redshift interval.

        Parameters
        ----------
        h : numpy.ndarray
            Structured lightcone catalog containing ``'z'``, ``'ra'``, and
            ``'dec'`` fields. Angular coordinates must be in degrees.
        z_min : float
            Lower redshift boundary of the shell.
        z_max : float
            Upper redshift boundary of the shell.

        Returns
        -------
        n_map : numpy.ndarray
            HEALPix number-density map in objects per square arcminute.
        """

        Mask = (h['z'] > z_min) & (h['z'] < z_max)
        pix  = hp.ang2pix(self.NSIDE, h['ra'][Mask], h['dec'][Mask], lonlat = True)
    
        unique_pix, idx_rep = np.unique(pix, return_inverse=True)

        n_map = np.zeros(hp.nside2npix(self.NSIDE))

        n_map[unique_pix]  += np.bincount(idx_rep)
        n_map /= self.pix_area

        return n_map

    def process(self, halo_lightcone_catalog):
        r"""
        Generate number-density maps for all configured redshift shells.

        Parameters
        ----------
        halo_lightcone_catalog : numpy.ndarray
            Structured halo lightcone catalog containing redshift ``'z'`` and
            angular coordinates ``'ra'`` and ``'dec'`` in degrees.

        Returns
        -------
        number_density : numpy.ndarray
            Number-density shells with shape ``(n_shells, n_pix)`` and units
            of objects per square arcminute.

        Notes
        -----
        Halos exactly on a redshift-bin edge are excluded because the shell
        selections use strict inequalities. Shells are submitted in random
        order for parallel load balancing and restored to redshift order in
        the output array.
        """

        
        def single_run(i):
            r"""Generate one indexed redshift-shell number-density map."""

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
    r"""
    Combine redshift-resolved number-density shells into tomographic bins.

    The shell-to-bin projection and normalization are inherited from
    :class:`MakeTomographicBins`.
    """

    def process(self, number_density_shells):
        r"""
        Project number-density shells into the configured tomographic bins.

        Parameters
        ----------
        number_density_shells : array_like
            Number-density maps with shape ``(n_shells, n_pix)``.

        Returns
        -------
        numpy.ndarray
            Tomographically binned number-density maps returned by the parent
            :class:`MakeTomographicBins` implementation.
        """

        return super().process(number_density_shells)