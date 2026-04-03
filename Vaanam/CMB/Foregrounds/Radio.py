import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc

from ..constants import c

__all__ = ['BaseL21LuminosityFunction', 'L21RadioFRILuminosityFunction', 'L21RadioFRIILuminosityFunction']


Mpc_to_m = 3.085677581491367e22
Jy_to_SI = 1e-26
        

class BaseL21LuminosityFunction:

    model_frequency = 151e6 #151 MHz represented in Hz
    Lstar = None
    m = None
    n = None
    M_min = 1e12
    
    def __init__(self, ccl_cosmo = None):

        if ccl_cosmo is None:
            print("NO COSMO OBJECT PROVIDED")
        
        self.ccl_cosmo = ccl_cosmo

        if ccl_cosmo is not None:
            #Destroy so that it's easier to pickle the class.
            #CCL's SwigPy objects are unpickle-able
            self.ccl_cosmo._pk_lin = {}
            self.ccl_cosmo._pk_nl  = {}

    
    def evaluate(self, Lx, z):

        phi = self._raw_phi(Lx) * self.number_density(z) * self._norm()

        return phi
    
    
    def _raw_phi(self, Lx):

        Lstr = self.Lstar
        Lr   = Lx / Lstr
        phi  = np.where(Lx > Lstr, np.power(Lr, self.m), np.power(Lr, self.n))
        phi  = np.where(Lx < self.Lmin, 0, phi)
        
        return phi
    
    def _norm(self):

        if self.n != 0:
            norm = np.log(10) / ((1 - np.power(self.Lmin / self.Lstar, self.n)) / self.n - 1/self.m)
        else:
            norm = np.log(10) / (np.log(self.Lstar / self.Lmin) - 1/self.m)

        return norm


    def _integrate(self, z, Lpower, Lmin, Lmax, nL):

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
        return self._integrate(z, 0, Lmin, Lmax, nL)
    
    def integrateL(self, z, Lmin = 1e16, Lmax = 1e35, nL = 100):
        return self._integrate(z, 1, Lmin, Lmax, nL)
    
    def integrateL2(self, z, Lmin = 1e16, Lmax = 1e35, nL = 100):
        return self._integrate(z, 2, Lmin, Lmax, nL)
    
    def _determine_Lmin(self, z, convergence = 1e-3, Lmin = 1e16, Lmax = 1e35):

        Lin  = np.geomspace(Lmin, Lmax, 100)
        Lsum = np.array([self.integrateL(z, L, Lmax, nL = 1000) for L in Lin])
        res  = 1 - Lsum / Lsum[0] #The first entry should be the most complete integral

        msk     = (np.diff(res, prepend = -1) != 0) & (res >= 0)
        Lchoice = np.interp(convergence, res[msk], Lin[msk])

        return Lchoice

    def sample(self, z, nu, Nsample, rng, Lmin, Lmax, nL = 1000):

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
        
        M   = np.geomspace(self.M_min, 1e16, 100)
        HMF = self.hmf(M, z)
        N   = self._get_N0(z) * np.power(M / self.M0, self.eta)
        nr  = np.trapz(N * HMF, np.log10(M))

        #Fudge factor. I needed to include this to match the Sehgal counts
        #Not quite sure where this comes from or how to handle this, but
        #just doing this for now..... Li++ note they tweaked Lmin so they
        #matched observations, so I guess this is how that factor translates
        #onto my end.
        nr  = nr * 0.1

        return nr
    

    def bias_effective(self, z): 
        
        M   = np.geomspace(self.M_min, 1e16, 100)
        HMF = self.hmf(M, z)
        N   = self._get_N0(z) * np.power(M / self.M0, self.eta)
        b   = self.bias(M, z)

        nr  = np.trapz(N * HMF * b, np.log10(M))
        dnr = np.trapz(N * HMF,     np.log10(M))
        bef = nr / dnr

        return bef
    
    
    def _get_N0(self, z):
        raise NotImplementedError("Implement a _get_N0 method, or use a derived Class")
    
    def hmf(self, M, z):

        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        import pyccl as ccl
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c = 0.251, Omega_b = 0.049, h = 0.7, sigma8 = 0.8, n_s = 0.96)
            h         = 0.7

        else:
            ccl_cosmo = self.ccl_cosmo
            h         = ccl_cosmo.cosmo.params.h

        hmf = ccl.halos.hmfunc.MassFuncTinker10(mass_def = '200c')
        pM  = hmf(ccl_cosmo, M / h, 1/(1 + z))

        return pM
    
    def bias(self, M, z):

        #Import within function (not module) so user can easily rewrite to remove CCL dependency
        import pyccl as ccl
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
        
        import pyccl as ccl
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c=0.251, Omega_b=0.049, h=0.7, sigma8=0.8, n_s=0.96)
        else:
            ccl_cosmo = self.ccl_cosmo
        a = 1.0 / (1.0 + z)
        # returns comoving radial distance in Mpc
        return ccl.comoving_radial_distance(ccl_cosmo, a)

    def Ez(self, z):
        
        import pyccl as ccl
        if self.ccl_cosmo is None:
            ccl_cosmo = ccl.Cosmology(Omega_c=0.251, Omega_b=0.049, h=0.7, sigma8=0.8, n_s=0.96)
        else:
            ccl_cosmo = self.ccl_cosmo
        a = 1.0 / (1.0 + z)
        return ccl.h_over_h0(ccl_cosmo, a)


    def dVdz_dOmega(self, z):

        c_km_s = 299792.458
        h      = self.ccl_cosmo.cosmo.params.h if self.ccl_cosmo is not None else 0.7
        H0     = 100.0 * h
        DM     = self.comoving_distance_Mpc(z)
        Hz     = H0 * self.Ez(z)
        
        return c_km_s * DM**2 / Hz

    def L151_from_S(self, S_Jy, z, nu_obs_Hz):
        
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        kcorr    = ((1.0 + z) * nu_obs_Hz / self.model_frequency)**0.8
        
        return 4.0 * np.pi * DM_m**2 * (1.0 + z) * (S_Jy * Jy_to_SI) * kcorr
    
    def LuminosityToS(self, L, z):
        
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        return L / (4.0 * np.pi * DM_m**2 * (1.0 + z)) / Jy_to_SI
    
    def SToLuminosity(self, S_Jy, z):
        
        DM_m     = self.comoving_distance_Mpc(z) * Mpc_to_m
        return S_Jy * (4.0 * np.pi * DM_m**2 * (1.0 + z)) * Jy_to_SI

    def dNdSdOmega(self, S_Jy, nu_obs_Hz, zmin=0.0, zmax=4.0, nz=100):
        z = np.linspace(zmin, zmax, nz)
        out = np.zeros_like(np.atleast_1d(S_Jy), dtype=float)

        for i, S in enumerate(np.atleast_1d(S_Jy)):
            L151 = self.L151_from_S(S, z, nu_obs_Hz)
            phi = np.array([self.evaluate(L151[j], z[j]) for j in range(len(z))])
            jac = 1.0 / (S * np.log(10.0))
            integrand = self.dVdz_dOmega(z) * phi * jac
            out[i] = np.trapz(integrand, z)

        return out if np.ndim(S_Jy) else out[0]

        
    
class L21RadioFRILuminosityFunction(BaseL21LuminosityFunction):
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

    def _get_N0(self, z): return self.N0 * np.power(1 + min(z, self.zp), self.delta)


class L21RadioFRIILuminosityFunction(BaseL21LuminosityFunction):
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
        
        norm = np.exp(-np.power((0 - self.zp)/self.sigL, 2)/2)

        if z < self.zp:
            N = self.N0 * np.exp(-np.power((z - self.zp)/self.sigL, 2)/2) / norm
        elif z >= self.zp:
            N = self.N0 * np.exp(-np.power((z - self.zp)/self.sigR, 2)/2) / norm
        else:
            raise ValueError(f"Somehow have value z = {z} and zp = {self.zp}. Failed")
                                 
        return N