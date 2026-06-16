import numpy as np
from astropy import units as u
from astropy.cosmology import Flatw0waCDM

__all__ = ['process_pkdgrav_halos']

def process_pkdgrav_halos(halos, OmegaM, h, w0, wa, Boxsize_Mpc):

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
