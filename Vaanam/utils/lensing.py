r"""
Convergence-shear conversions and the intrinsic-alignment normalization.

:func:`kappa_to_shear` and :func:`shear_to_kappa` convert between curved-sky convergence and
shear maps by Kaiser-Squires inversion, and :func:`compute_rho_c1` gives
:math:`\rho_{\mathrm{crit},0}C_1`.
"""

import numpy as np
import healpy as hp

from . import sht

from astropy.cosmology import Flatw0waCDM, units as cosmo_u
from astropy import units as u

__all__ = ['kappa_to_shear', 'shear_to_kappa', 'compute_rho_c1']

def kappa_to_shear(kappaE, kappaB, lmax = None):
    """
    Provide E modes and B modes of specific kappa map
    Returns gamma1 and gamma2. Uses KS inversion
    """

    NSIDE = hp.npix2nside(kappaE.size)
    lmax  = 2*NSIDE if lmax is None else lmax

    ell, emm = hp.Alm.getlm(lmax=lmax)

    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        alms   = sht.map2alm(kappaE, lmax=lmax, pol=False)
        kalmsE = alms/(ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

        alms   = sht.map2alm(kappaB, lmax=lmax, pol=False)
        kalmsB = alms/(ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

    #Set monopole terms to 0
    kalmsE[ell == 0] = 0.0
    kalmsB[ell == 0] = 0.0

    #First entry of kalmsE is a dummy entry. Just need 2nd two entries of E and B modes
    _, gamma1, gamma2 = sht.alm2map([kalmsE,kalmsE,kalmsB], nside = NSIDE, lmax  = lmax, pol=True)

    return gamma1, gamma2


def shear_to_kappa(gamma1, gamma2, lmax = None):

    '''
    Takes in g1 and g2 maps and returns the E- and B-mode convergence maps
    (unsmoothed), using the Kaiser-Squires inversion.
    g1 and g2 needs to be masked before passing in.

    The harmonic analysis uses HEALPix pixel weights with no iterations
    (see ``Vaanam.utils.sht``). For a pure E-mode shear field with power up to
    lmax = 2 * NSIDE, this leaves a spurious B-mode of about 3e-4 of the E-mode
    rms, from the quadrature error above l ~ NSIDE.
    '''

    NSIDE = hp.npix2nside(gamma1.size)
    lmax  = 2*NSIDE if lmax is None else lmax

    KQU_masked_maps = [gamma1, gamma1, gamma2] #First entry is a dummy. Need only 2nd and 3rd.

    alms = sht.map2alm(KQU_masked_maps, lmax=lmax, pol=True)
    ell, emm = hp.Alm.getlm(lmax=lmax)

    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        almsE = alms[1] * (ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5
        almsB = alms[2] * (ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

    #set monopole and dipole to 0
    almsE[ell < 2] = 0.0
    almsB[ell < 2] = 0.0

    E_map = sht.alm2map(almsE, nside = NSIDE, lmax = lmax, pol=False)
    B_map = sht.alm2map(almsB, nside = NSIDE, lmax = lmax, pol=False)
    
    return E_map, B_map


def compute_rho_c1(OmegaM, h, w0 = -1, wa = 0.0):

    r"""
    Compute the intrinsic-alignment normalization
    :math:`\rho_{\mathrm{crit},0} C_1`.

    Parameters
    ----------
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    h : float
        Dimensionless Hubble parameter, defined through
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float, optional
        Constant dark-energy equation-of-state parameter.

    Returns
    -------
    rho_c1 : float
        Product of the present-day critical density and the conventional
        intrinsic-alignment normalization
        :math:`C_1 = 5\times10^{-14}\,\mathrm{Mpc}^3\,
        M_\odot^{-1}h^{-2}`.

    Notes
    -----
    The calculation explicitly removes the little-:math:`h` unit before
    converting :math:`C_1` to CGS units.
    """


    cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
    
    c1     = 5e-14 * u.Mpc**3/(u.solMass * cosmo_u.littleh**2)
    c1_cgs = (c1* (cosmo_u.littleh/h)**2).cgs
    rho_c1 = (c1_cgs*cosmo_fiducial.critical_density(0)).value

    return rho_c1