"""
Particle number-count shells from periodic simulation boxes.

:class:`MakeLightconeShell` replicates the box around the observer, selects particles within
a comoving radial interval, and projects them onto a HEALPix map.
"""

import numpy as np
from astropy.cosmology import FlatwCDM
import healpy as hp
from astropy import units as u
import joblib

__all__ = ['MakeLightconeShell']

class MakeLightconeShell(object):

    r"""
    Construct a curved-sky particle number-count shell from a periodic simulation.

    Particle positions from a periodic Cartesian simulation box are replicated
    around the observer, selected within a specified comoving radial interval,
    and projected onto a HEALPix map. Each map pixel contains the total number
    of particles falling within that angular pixel and radial shell.

    Parameters
    ----------
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    h : float
        Dimensionless Hubble parameter, defined through
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float
        Constant dark-energy equation-of-state parameter.
    z_min : float
        Lower redshift boundary of the lightcone shell.
    z_max : float
        Upper redshift boundary of the lightcone shell.
    Boxsize : float
        Side length of the periodic simulation box, in the same comoving
        distance units used for the particle positions.
    NSIDE : int
        HEALPix resolution parameter of the output number-count map.
    njobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.

    Attributes
    ----------
    cosmo_fiducial : astropy.cosmology.FlatwCDM
        Fiducial flat constant-:math:`w` cosmology used to convert redshift
        boundaries to comoving distances.
    z_bin_edges : list of float
        Lower and upper redshift boundaries of the shell.
    comoving_edges : numpy.ndarray
        Lower and upper comoving radial boundaries of the shell.
    NSIDE : int
        HEALPix resolution parameter of the output map.
    Boxsize : float
        Side length of the periodic simulation box.
    njobs : int
        Number of parallel workers.
    """


    def __init__(self, OmegaM, h, w0, z_min, z_max, Boxsize, NSIDE, njobs = -1):

        r"""
        Initialize the particle lightcone-shell generator.

        Parameters
        ----------
        OmegaM : float
            Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
        h : float
            Dimensionless Hubble parameter, defined through
            :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
        w0 : float
            Constant dark-energy equation-of-state parameter.
        z_min : float
            Lower redshift boundary of the shell.
        z_max : float
            Upper redshift boundary of the shell.
        Boxsize : float
            Side length of the periodic simulation box, in the same distance
            units as the particle coordinates.
        NSIDE : int
            HEALPix resolution parameter of the output map.
        njobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all available
            CPUs.
        """


        self.cosmo_fiducial = FlatwCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = [z_min, z_max]
        self.NSIDE          = NSIDE

        comoving_edges      = self.cosmo_fiducial.comoving_distance(self.z_bin_edges).value
        self.comoving_edges = comoving_edges

        self.Boxsize = Boxsize
        self.njobs   = njobs


    def process(self, pos):

        r"""
        Replicate particles and project the selected radial shell onto HEALPix.

        The periodic simulation box is replicated sufficiently many times to
        cover the outer comoving radius of the requested shell. Each replica is
        processed independently, and the resulting HEALPix pixel indices are
        accumulated into a full-sky particle number-count map.

        Parameters
        ----------
        pos : array_like
            Cartesian particle positions with shape ``(n_particles, 3)``.
            Coordinates must use the same comoving distance units as
            ``Boxsize`` and ``self.comoving_edges``.

        Returns
        -------
        Ncounts : numpy.ndarray
            Full-sky HEALPix particle number-count map with
            ``hp.nside2npix(self.NSIDE)`` pixels.

        Notes
        -----
        The output contains raw particle counts per pixel and is not divided by
        pixel area or converted to a density contrast.
        """

        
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

        r"""
        Process one periodic replica of the simulation volume.

        Particle positions are shifted by the requested integer box offsets,
        restricted to the configured comoving radial shell, and converted to
        HEALPix pixel indices.

        Parameters
        ----------
        pos : array_like
            Cartesian particle positions with shape ``(n_particles, 3)``.
        x_i : int
            Periodic replica offset along the first Cartesian axis.
        y_i : int
            Periodic replica offset along the second Cartesian axis.
        z_i : int
            Periodic replica offset along the third Cartesian axis.

        Returns
        -------
        hpix : numpy.ndarray
            HEALPix pixel index of every particle from this replica that lies
            within the requested radial shell.
        """

        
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