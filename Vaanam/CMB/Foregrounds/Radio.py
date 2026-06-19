import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc

from ..constants import c

__all__ = ['BaseL21Luminosity', 'L21FRILuminosity', 'L21FRIILuminosity']


Mpc_to_m = 3.085677581491367e22
Jy_to_SI = 1e-26

class BaseL21Luminosity:


    r"""
    Base model for the Li et al. radio luminosity function.
    
    Derived classes define the population-specific luminosity, halo-occupation, redshift-evolution, and beaming parameters.
    """
    model_frequency = 151e6 #151 MHz represented in Hz
    Lstar = None
    m = None
    n = None
    M_min = 1e12
    
    def __init__(self, ccl_cosmo = None):


        r"""
        Initialize the luminosity-function model and optional CCL cosmology.
        
        Parameters
        ----------
        ccl_cosmo : pyccl.Cosmology, optional
            Cosmology used for halo statistics, distances, and expansion rates.
        """
        if ccl_cosmo is None:
            print("NO COSMO OBJECT PROVIDED")
        
        self.ccl_cosmo = ccl_cosmo

        if ccl_cosmo is not None:
            #Destroy so that it's easier to pickle the class.
            #CCL's SwigPy objects are unpickle-able
            self.ccl_cosmo._pk_lin = {}
            self.ccl_cosmo._pk_nl  = {}

    
    def evaluate(self, Lx, z):


        r"""
        Evaluate the luminosity function at the requested luminosity and redshift.
        
        Parameters
        ----------
        Lx : array_like
            Radio luminosity at the model reference frequency.
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        phi : numpy.ndarray
            Differential number density per decade in luminosity.
        """
        phi = self._raw_phi(Lx) * self.number_density(z) * self._norm()

        return phi
    
    
    def _raw_phi(self, Lx):


        r"""
        Evaluate the unnormalized broken-power-law luminosity dependence.
        
        Parameters
        ----------
        Lx : array_like
            Radio luminosity at the model reference frequency.
        
        Returns
        -------
        phi : numpy.ndarray
            Unnormalized broken-power-law luminosity-function shape.
        """
        Lstr = self.Lstar
        Lr   = Lx / Lstr
        phi  = np.where(Lx > Lstr, np.power(Lr, self.m), np.power(Lr, self.n))
        phi  = np.where(Lx < self.Lmin, 0, phi)
        
        return phi
    
    def _norm(self):


        r"""
        Compute the analytic normalization of the broken power law.
        
        Returns
        -------
        norm : float
            Multiplicative normalization of the luminosity-function shape.
        """
        if self.n != 0:
            norm = np.log(10) / ((1 - np.power(self.Lmin / self.Lstar, self.n)) / self.n - 1/self.m)
        else:
            norm = np.log(10) / (np.log(self.Lstar / self.Lmin) - 1/self.m)

        return norm


    def _integrate(self, z, Lpower, Lmin, Lmax, nL):


        r"""
        Integrate a luminosity moment over logarithmic luminosity.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        Lpower : float
            Power of luminosity included in the integrand.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        nL : int
            Number of logarithmically spaced luminosity samples.
        
        Returns
        -------
        out : float or numpy.ndarray
            Integrated luminosity moment at each redshift.
        """
        z      = np.atleast_1d(z).astype(float)
        out    = np.zeros_like(z)
        Lrange = np.geomspace(Lmin, Lmax, nL)
        log10L = np.log10(Lrange)

        for i in range(z.size):
            
            dphidL = self.evaluate(Lrange, z[i])
            out[i] = np.trapz(dphidL * np.power(Lrange, Lpower), log10L)

        if out.size == 1: out = out[0]
        
        return out
    
    def integrateN(self, z, Lmin = 1e16, Lmax = 1e35, nL = 100):

        r"""
        Integrate the source number density over luminosity.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        nL : int
            Number of logarithmically spaced luminosity samples.
        
        Returns
        -------
        number_density : float or numpy.ndarray
            Zeroth luminosity moment.
        """
        return self._integrate(z, 0, Lmin, Lmax, nL)
    
    def integrateL(self, z, Lmin = 1e16, Lmax = 1e35, nL = 100):

        r"""
        Integrate the first luminosity moment.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        nL : int
            Number of logarithmically spaced luminosity samples.
        
        Returns
        -------
        luminosity_density : float or numpy.ndarray
            First luminosity moment.
        """
        return self._integrate(z, 1, Lmin, Lmax, nL)
    
    def integrateL2(self, z, Lmin = 1e16, Lmax = 1e35, nL = 100):

        r"""
        Integrate the second luminosity moment.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        nL : int
            Number of logarithmically spaced luminosity samples.
        
        Returns
        -------
        second_moment : float or numpy.ndarray
            Second luminosity moment.
        """
        return self._integrate(z, 2, Lmin, Lmax, nL)
    
    def _determine_Lmin(self, z, convergence = 1e-3, Lmin = 1e16, Lmax = 1e35):


        r"""
        Determine a lower luminosity limit from integral convergence.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        convergence : float, optional
            Allowed fractional loss in the integrated luminosity.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        
        Returns
        -------
        Lchoice : float
            Lower luminosity threshold satisfying the requested convergence.
        """
        Lin  = np.geomspace(Lmin, Lmax, 100)
        Lsum = np.array([self.integrateL(z, L, Lmax, nL = 1000) for L in Lin])
        res  = 1 - Lsum / Lsum[0] #The first entry should be the most complete integral

        msk     = (np.diff(res, prepend = -1) != 0) & (res >= 0)
        Lchoice = np.interp(convergence, res[msk], Lin[msk])

        return Lchoice

    def sample(self, z, nu, Nsample, rng, Lmin, Lmax, nL = 1000):


        r"""
        Draw frequency-dependent radio luminosities from the source model.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        nu : float or array_like
            Observing frequency or frequencies in Hz.
        Nsample : int
            Number of source luminosities to draw.
        rng : numpy.random.Generator
            Random-number generator.
        Lmin : float
            Lower luminosity limit.
        Lmax : float
            Upper luminosity limit.
        nL : int
            Number of logarithmically spaced luminosity samples.
        
        Returns
        -------
        L_rvs : numpy.ndarray
            Sampled luminosities, with frequency on the final axis when applicable.
        
        Notes
        -----
        The method inverse-transform samples total luminosity, applies random jet orientation, and combines beamed core emission with unbeamed lobe emission.
        """
        L          = np.geomspace(Lmin, Lmax, nL)
        log10L     = np.log10(L)
        dn_dlog10L = self.evaluate(L, z)

        #Subtract off so the first cumulative probability is 0
        cumulative = (np.cumsum(dn_dlog10L) - dn_dlog10L[0]) / np.sum(dn_dlog10L[1:])
        
        #And need a mask to make sure we don't get non-bijective functions when
        #inverting the relationship.
        diff       = np.diff(cumulative, prepend = -1)
        safemsk    = (diff != 0) & (diff > 0)
        log10L_rvs = interpolate.PchipInterpolator(cumulative[safemsk], log10L[safemsk], extrapolate = False)(rng.uniform(0, 1, size = Nsample))
        L_rvs      = np.power(10, log10L_rvs)

        costheta   = rng.uniform(0, 1, size = Nsample)
        beta       = np.sqrt(1 - 1/self.gamma**2)
        Btheta     = (np.power(1 - beta * costheta, -2) + np.power(1 + beta * costheta, -2))/2
        Robs       = self.Rint * Btheta

        Lint       = L_rvs * (1 + self.Rint) / (1 + Robs)
        Llint      = Lint / (1 + self.Rint)
        Lcbeam     = Llint * Robs

        a1         = rng.uniform(*self.a1, Nsample)
        a2         = rng.uniform(*self.a2, Nsample)
        a3         = rng.uniform(*self.a3, Nsample)

        nu         = np.atleast_1d(nu) * (1 + z) #nu is observed freq, and we want rest-frame freq
        rnu        = np.log10(nu / 1e9)[:, None]
        r151       = np.log10(np.atleast_1d(self.model_frequency) / 1e9)[:, None]
        cnu        = np.power(10, a1*rnu  + a2*rnu**2  + a3*rnu**3)
        c151       = np.power(10, a1*r151 + a2*r151**2 + a3*r151**3)
        
        #Compute the two indivudual components separately
        Lcbeam     = Lcbeam * cnu / c151
        Llint      = Llint * np.power(nu / self.model_frequency, -0.8)[:, None]

        L_rvs      = Lcbeam + Llint
        L_rvs      = L_rvs.T #So frequencies are on the 2nd axis
    
        if L_rvs.shape[1] == 1:
            L_rvs  = np.squeeze(L_rvs, axis = 1)

        if L_rvs.shape[0] == 1:
            L_rvs  = np.squeeze(L_rvs, axis = 0)
        
        return L_rvs
    

    def number_density(self, z): 
        

        r"""
        Compute the comoving source number density from the halo occupation.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        nr : float
            Comoving source number density.
        
        Notes
        -----
        A factor of 0.1 is applied to reproduce the source-count normalization used by the model.
        """
        M   = np.geomspace(self.M_min, 1e16, 100)
        HMF = self.hmf(M, z)
        N   = self._get_N0(z) * np.power(M / self.M0, self.eta)
        nr  = np.trapz(N * HMF, np.log10(M))

        #Fudge factor. I needed to include this to match the Sehgal counts
        #Li++ note they tweaked Lmin so they matched observations (since Lmin
        #set the dN/dS normalization) and this is how that tweak translates 
        #onto my end.
        nr  = nr * 0.1

        return nr
    

    def bias_effective(self, z): 
        

        r"""
        Compute the effective linear bias of the radio-source population.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        bef : float
            Halo-occupation-weighted linear bias.
        """
        M   = np.geomspace(self.M_min, 1e16, 100)
        HMF = self.hmf(M, z)
        N   = self._get_N0(z) * np.power(M / self.M0, self.eta)
        b   = self.bias(M, z)

        nr  = np.trapz(N * HMF * b, np.log10(M))
        dnr = np.trapz(N * HMF,     np.log10(M))
        bef = nr / dnr

        return bef
    
    
    def _get_N0(self, z):

        r"""
        Evaluate the redshift-dependent halo-occupation normalization.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Raises
        ------
        NotImplementedError
            Always raised by the base class.
        """
        raise NotImplementedError("Implement a _get_N0 method, or use a derived Class")
    
    def hmf(self, M, z):

        r"""
        Evaluate the Tinker halo mass function.
        
        Parameters
        ----------
        M : array_like
            Halo masses in :math:`M_\odot/h`.
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        pM : numpy.ndarray
            Halo mass function returned by CCL.
        """
        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        try:
            import pyccl as ccl
        except:
            raise ImportError("Could not import pyccl. Either implement your own hmf routine or install ccl")
        
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c = 0.251, Omega_b = 0.049, h = 0.7, sigma8 = 0.8, n_s = 0.96)
            h         = ccl_cosmo.comso.param.h

        else:
            ccl_cosmo = self.ccl_cosmo
            h         = ccl_cosmo.cosmo.params.h

        hmf = ccl.halos.hmfunc.MassFuncTinker10(mass_def = '200c')
        pM  = hmf(ccl_cosmo, M / h, 1/(1 + z))

        return pM
    
    
    def bias(self, M, z):
        r"""
        Evaluate the Tinker linear halo bias.
        
        Parameters
        ----------
        M : array_like
            Halo masses in :math:`M_\odot/h`.
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        bM : numpy.ndarray
            Linear halo bias.
        """
        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        try:
            import pyccl as ccl
        except:
            raise ImportError("Could not import pyccl. Either implement your own bias routine or install ccl")
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c = 0.251, Omega_b = 0.049, h = 0.7, sigma8 = 0.8, n_s = 0.96)
            h         = 0.7

        else:
            ccl_cosmo = self.ccl_cosmo
            h         = ccl_cosmo.cosmo.params.h

        bias = ccl.halos.HaloBiasTinker10(mass_def = '200c')
        bM   = bias(ccl_cosmo, M / h, 1/(1 + z))

        return bM
    
    def comoving_distance_Mpc(self, z):
        

        r"""
        Compute the comoving radial distance in Mpc.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        distance : float or numpy.ndarray
            Comoving radial distance in Mpc.
        """
        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        try:
            import pyccl as ccl
        except:
            raise ImportError("Could not import pyccl. Either implement your own comoving distance routine or install ccl")
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c=0.251, Omega_b=0.049, h=0.7, sigma8=0.8, n_s=0.96)
        else:
            ccl_cosmo = self.ccl_cosmo
        a = 1.0 / (1.0 + z)
        # returns comoving radial distance in Mpc
        return ccl.comoving_radial_distance(ccl_cosmo, a)

    def Ez(self, z):
        

        r"""
        Evaluate the dimensionless expansion rate.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        Ez : float or numpy.ndarray
            Dimensionless expansion rate :math:`H(z)/H_0`.
        """
        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        try:
            import pyccl as ccl
        except:
            raise ImportError("Could not import pyccl. Either implement your own Ez routine or install ccl")
        
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c=0.251, Omega_b=0.049, h=0.7, sigma8=0.8, n_s=0.96)
        else:
            ccl_cosmo = self.ccl_cosmo
        a = 1.0 / (1.0 + z)
        return ccl.h_over_h0(ccl_cosmo, a)


    def dVdz_dOmega(self, z):


        r"""
        Compute the differential comoving volume per redshift and solid angle.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        volume_element : float or numpy.ndarray
            Differential comoving volume per redshift and solid angle.
        """
        c_km_s = 299792.458
        h      = self.ccl_cosmo.cosmo.params.h if self.ccl_cosmo is not None else 0.7
        H0     = 100.0 * h
        DM     = self.comoving_distance_Mpc(z)
        Hz     = H0 * self.Ez(z)
        
        return c_km_s * DM**2 / Hz

    def L151_from_S(self, S_Jy, z, nu_obs_Hz):
        

        r"""
        Convert observed flux density to rest-frame 151 MHz luminosity.
        
        Parameters
        ----------
        S_Jy : float or array_like
            Observed flux density in Jy.
        z : float or array_like
            Source redshift.
        nu_obs_Hz : float
            Observing frequency in Hz.
        
        Returns
        -------
        L151 : float or numpy.ndarray
            Rest-frame 151 MHz spectral luminosity.
        """
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        kcorr    = ((1.0 + z) * nu_obs_Hz / self.model_frequency)**0.8
        
        return 4.0 * np.pi * DM_m**2 * (1.0 + z) * (S_Jy * Jy_to_SI) * kcorr
    
    def LuminosityToS(self, L, z):
        

        r"""
        Convert spectral luminosity to observed flux density.
        
        Parameters
        ----------
        L : array_like
            Spectral luminosity.
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        S_Jy : float or numpy.ndarray
            Observed flux density in Jy.
        """
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        return L / (4.0 * np.pi * DM_m**2 * (1.0 + z)) / Jy_to_SI
    
    def SToLuminosity(self, S_Jy, z):
        

        r"""
        Convert observed flux density to spectral luminosity.
        
        Parameters
        ----------
        S_Jy : float or array_like
            Observed flux density in Jy.
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        L : float or numpy.ndarray
            Spectral luminosity.
        """
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        return S_Jy * (4.0 * np.pi * DM_m**2 * (1.0 + z)) * Jy_to_SI

    def dNdSdOmega(self, S_Jy, nu_obs_Hz, zmin=0.0, zmax=4.0, nz=100):

        r"""
        Compute differential source counts per flux and solid angle.
        
        Parameters
        ----------
        S_Jy : float or array_like
            Observed flux density in Jy.
        nu_obs_Hz : float
            Observing frequency in Hz.
        zmin : float, optional
            Lower redshift integration limit.
        zmax : float, optional
            Upper redshift integration limit.
        nz : int, optional
            Number of redshift samples.
        
        Returns
        -------
        counts : float or numpy.ndarray
            Differential source counts per flux and solid angle.
        """
        z   = np.linspace(zmin, zmax, nz)
        out = np.zeros_like(np.atleast_1d(S_Jy), dtype=float)

        for i, S in enumerate(np.atleast_1d(S_Jy)):
            
            L151 = self.L151_from_S(S, z, nu_obs_Hz)
            phi  = np.array([self.evaluate(L151[j], z[j]) for j in range(len(z))])
            jac  = 1.0 / (S * np.log(10.0))
            
            integrand = self.dVdz_dOmega(z) * phi * jac
            out[i]    = np.trapz(integrand, z)

        return out if np.ndim(S_Jy) else out[0]

        
    
class L21FRILuminosity(BaseL21Luminosity):

    r"""
    Li et al. radio luminosity-function model for FRI sources.
    
    This class supplies the FRI parameters used by the base model.
    """
    Lstar = np.power(10, 24.0)
    m     = -1.55
    n     = 0.0
    N0    = 1
    M0    = 4e13
    eta   = 0.1
    zp    = 0.8
    delta = 3
    a1    = [-0.12, 0.07]
    a2    = [-0.34, 0.99]
    a3    = [-0.75, -0.23]
    Rint  = np.power(10, -2.6)
    gamma = 6
    Lmin  = 2.5e23

    def _get_N0(self, z): 
        r"""
        Evaluate the FRI halo-occupation normalization.

        Parameters
        ----------
        z : float or array_like
            Source redshift.

        Returns
        -------
        N0_z : float
            Redshift-dependent FRI occupation normalization.
        """
        return self.N0 * np.power(1 + min(z, self.zp), self.delta)


class L21FRIILuminosity(BaseL21Luminosity):

    r"""
    Li et al. radio luminosity-function model for FRII sources.
    
    This class supplies the FRII parameters used by the base model.
    """
    Lstar = np.power(10, 27.5)
    m     = -1.6
    n     = -0.65
    N0    = 0.015
    M0    = 3e15
    eta   = 0.1
    zp    = 1.3
    sigL  = 0.4
    sigR  = 0.73
    a1    = [-0.12, 0.07]
    a2    = [-0.34, 0.99]
    a3    = [-0.75, -0.23]
    Rint  = np.power(10, -2.8)
    gamma = 8
    Lmin  = 4e23

    def _get_N0(self, z): 
        

        r"""
        Evaluate the FRII halo-occupation normalization.
        
        Parameters
        ----------
        z : float or array_like
            Source redshift.
        
        Returns
        -------
        N : float
            Redshift-dependent FRII occupation normalization.
        """
        norm = np.exp(-np.power((0 - self.zp)/self.sigL, 2)/2)

        if z < self.zp:
            N = self.N0 * np.exp(-np.power((z - self.zp)/self.sigL, 2)/2) / norm
        elif z >= self.zp:
            N = self.N0 * np.exp(-np.power((z - self.zp)/self.sigR, 2)/2) / norm
        else:
            raise ValueError(f"Somehow have value z = {z} and zp = {self.zp}. Failed")
                                 
        return N