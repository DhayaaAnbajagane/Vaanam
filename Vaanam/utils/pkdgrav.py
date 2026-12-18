"""
Reader for PKDGRAV halo catalogs.

:func:`process_pkdgrav_halos` converts a PKDGRAV halo catalog to the standard lightcone
catalog format, in comoving Mpc and solar masses.
"""

import numpy as np
from astropy import units as u
from astropy.cosmology import Flatw0waCDM

__all__ = ['process_pkdgrav_halos']

def process_pkdgrav_halos(halos, OmegaM, h, w0, wa, Boxsize_Mpc):

    r"""
    Convert a PKDGRAV halo catalog to the standard lightcone catalog format.

    Halo positions, radii, and masses are converted from PKDGRAV simulation
    units to comoving Mpc and solar masses. Cartesian positions are shifted
    from the simulation convention centered on zero to coordinates spanning
    the interval from zero to the box size.

    Parameters
    ----------
    halos : structured array
        PKDGRAV halo catalog containing the fields ``rPot``, ``rcen``,
        ``rMax``, and ``fMAss``.
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    h : float
        Dimensionless Hubble parameter, defined through
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float
        Present-day dark-energy equation-of-state parameter.
    wa : float
        Time-variation parameter of the dark-energy equation of state.
    Boxsize_Mpc : float
        Comoving side length of the simulation box in Mpc.

    Returns
    -------
    Catalog : numpy.ndarray
        Structured halo catalog with fields ``M``, ``rhalf``, ``x``, ``y``,
        and ``z``. Masses are in :math:`M_\odot`; positions and half-mass
        radii are in comoving Mpc.

    Notes
    -----
    The particle-mass normalization is obtained from the present-day critical
    density and the comoving box volume. The PKDGRAV mass field is assumed to
    already include the simulation-specific matter-density and particle-count
    normalization factors.
    """


    cosmo_fiducial = Flatw0waCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
    rho_crit       = cosmo_fiducial.critical_density(0).to(u.Msun/ u.Mpc ** 3)
    Lbox           = Boxsize_Mpc * u.Mpc

    #Sim units for particle mass already have 1/Nparticle and omega_M factors in them. 
    #We save particle mass in units of Msun (not Msun/h)
    particle_mass  = (rho_crit * Lbox**3).value

    t       = np.float64
    Catalog = np.zeros(len(halos), dtype = [('M', t), ('rhalf', t), ('x', t), ('y', t), ('z', t)])

    #Positions go from -0.5 < r < 0.5 in box units.
    #Need to transform to Mpc/h units, 0 < r < L_box
    #All distances are comoving Mpc (not Mpc/h)
    halo_center = Boxsize_Mpc * (halos["rPot"] + halos["rcen"] + 0.5)
    halo_center = np.array(halo_center)
    Catalog['x'] = halo_center[:,0]
    Catalog['y'] = halo_center[:,1]
    Catalog['z'] = halo_center[:,2]

    Catalog['rhalf'] = Boxsize_Mpc * halos["rMax"] #In Mpc (NOT Mpc/h)
    Catalog['M']     = halos['fMAss']*particle_mass #In Msun (NOT Msun/h) 

    return Catalog