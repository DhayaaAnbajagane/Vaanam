import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc
from tqdm import tqdm

from .Bandpass import EnergyBandPass
from ..utils import MakeTomographicBins, BaseMemmapParallel, poisson_sample_fast, keyed_uniform

Mpc2cm   = 3.085677581491367e+22 * 1e2
kev2ergs = 1.60218e-9

def zeta(z): return z


class MakeAGNCountRate(BaseMemmapParallel):

    def __init__(self, RhoEmission, OmegaM, h, w0, z_bin_edges, b_AGN = 1, 
                 seed = None, L_min = 1e37, L_max = 1e50, nL = 100, method_swap_threshold = 30,
                 mask_threshold = np.inf, use_abundance_match = False,
                 n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges
        self.b_AGN          = b_AGN
        self.RhoEmission    = RhoEmission
        self.seed           = seed
        self.mask_threshold = mask_threshold

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_center) #Get redshift at the central radius of each radial shell

        self.comoving_edges  = comoving_edges
        self.comoving_center = comoving_center
        self.delta_chi       = comoving_edges[1:] - comoving_edges[:-1]
        self.z_center        = z_center

        #At what number counts per pixel do we swap to a field-based method
        #instead of a catalog-based one
        self.method_swap_threshold = method_swap_threshold

        #Should we abundance match the Lx samples using the local density
        self.use_abundance_match   = use_abundance_match


        self.L_min = L_min
        self.L_max = L_max
        self.nL    = nL

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)
        
        
    def _process_nopoisson(self, density_shells):
        
        shape = density_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells); del density_shells; gc.collect()

        AGN_prefactor = self.RhoEmission.evaluate(self.z_center) * self.delta_chi
        A = 0
        d = np.load(path, mmap_mode = 'r')
        for i in range(shape[0]):
            A += 1/(4*np.pi) * AGN_prefactor[i]*(1 + self.b_AGN*d[i]) #AGN factor already contains the comoving dchi term

        #Cleanup tmpfile after use is done
        os.remove(path)

        return A


    def process(self, density_shells):
        
        shape = density_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells); del density_shells; gc.collect()

        inseeds = np.random.default_rng(self.seed).integers(0, 2**60, 10)
        seeds_a = np.random.default_rng(inseeds[0]).integers(0, 2**60, shape[0])
        seeds_b = np.random.default_rng(inseeds[1]).integers(0, 2**60, shape[0])

        SAVEINT = np.random.randint(2**60)

        def single_run(i_array):

            d     = np.load(path, mmap_mode = 'r')

            i_beg = np.min(i_array)
            i_end = np.max(i_array)

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_agnshell_{i_beg}_{i_end}.npy'
            np.save(rpath, np.zeros(d.shape[1], dtype = float))
            rhoL  = np.load(rpath, mmap_mode = 'r+')

            for i in i_array:

                #Generate two seeds for each shell. First is for poisson sampling
                #the field, and second is for poisson sampling the Luminosity
                rng_a = np.random.default_rng(seed = seeds_a[i])
                rng_b = np.random.default_rng(seed = seeds_b[i])
                
                #Volume factors to use for different things
                V           = 4*np.pi/3* (self.comoving_edges[i+1]**3 - self.comoving_edges[i]**3)
                Area        = shape[1] #In units of pixel counts
                
                #Comoving to physical density. Keep 1 factor as comoving since we'll integrate over dchi
                #Convert from 1/Mpc^3 to 1/cm^2/Mpc. We keep the last 1/Mpc cause we'll integrate along the LoS.
                #Note the LoS integration is somewhat implicit as it shows up in our conversion of 3D --> 2D n_density.
                UnitFactor  = 1/(4*np.pi) * 1/Mpc2cm**2 * (1 + self.z_center[i])**2

                #Now estimate the comoving area per pixel using a simple volume relation
                #Because the observable below is naively the luminosity per pixel.
                A_perp      = (self.comoving_edges[i+1]**3 - self.comoving_edges[i]**3) / (3*self.delta_chi[i]) * (4*np.pi / shape[1])
                    
                #Generate one seed per Luminosity Source Sample since we can have multiple
                seed_Lsamp  = rng_b.integers(0, 2**60, len(self.RhoEmission.Luminosity),)

                #Loop over all the different components.
                for L, I, seed_Li in zip(self.RhoEmission.Luminosity, self.RhoEmission.InstrumentResponse, seed_Lsamp):

                    n_3D = L.integrateN(self.z_center[i], Lmin = self.L_min, Lmax = self.L_max, nL = self.nL)
                    N_2D = n_3D * V / Area
                    norm = 1 / A_perp / kev2ergs
                    Normfactor = I.evaluate(self.z_center[i]) * norm
                    
                    #For each luminosity sample, generate a seed per index.
                    #We HAVE to do this to ensure noise is highly correlated across realizations.
                    #To be memory efficient, we generate the seed once at a time.
                    Lrng = np.random.default_rng(seed = seed_Li)


                    L2P  = (I.evaluate(self.z_center[i]) / kev2ergs /
                            (4 * np.pi * (Mpc2cm * self.comoving_center[i] * (1 + self.z_center[i]))**2))
                            
                    #If we have too few objects per pixel, then use a standard poisson-sampling technique
                    if N_2D < self.method_swap_threshold:
                        Nagn = N_2D * (1 + self.b_AGN * d[i])
                        uobs = rng_a.uniform(0, 1, size = Nagn.size)
                        Nobs = poisson_sample_fast(uobs, Nagn)

                        del uobs, Nagn
                        
                        if np.sum(Nobs) == 0: continue

                        inds_array = np.array_split(np.arange(Nobs.size), 20)
                        seed_array = Lrng.integers(0, 2**60, len(inds_array))

                        for inds, seed_inds in zip(inds_array, seed_array):
                            nher = Nobs[inds]
                            hpix = np.repeat(inds, nher)
                            offs = np.repeat(np.arange(nher.size), nher)
                            offs = np.arange(nher.sum()) - np.repeat(np.cumsum(nher) - nher, nher)
                            rvs  = keyed_uniform(seed_inds, hpix, offs)
                            Lrvs = L.rvs2Luminosity(self.z_center[i], hpix.size, rvs, self.L_min, self.L_max, self.nL)
                            
                            #Convert Luminosity to photon count rate
                            #and then mask objects above a limit
                            Prvs = np.atleast_1d(Lrvs) * L2P
                            msk  = Prvs < self.mask_threshold

                            if self.use_abundance_match:
                                #Abundance match so higher luminosity appears in higher density regions
                                pass
                            
                            rhoL += np.bincount(hpix[msk], weights = Lrvs[msk], minlength = Nobs.size) * Normfactor * UnitFactor

                        del hpix, Lrvs, Nobs; gc.collect()

                    
                    else:
                        
                        Lmean = L.integrateL(self.z_center[i],  self.L_min, self.L_max, self.nL)
                        Lvar  = L.integrateL2(self.z_center[i], self.L_min, self.L_max, self.nL)
                        n_eff = Lmean**2 / Lvar
                        n_eff = n_eff * V / Area
                        Nagn  = n_eff * (1 + self.b_AGN * d[i])
                        uobs  = rng_a.uniform(0, 1, size = Nagn.size)
                        Nobs  = poisson_sample_fast(uobs, Nagn)

                        del uobs, Nagn

                        rhoP  = Lmean * Nobs / n_eff
                        rhoL += rhoP * Normfactor * UnitFactor

            return i_array


        with joblib.parallel_backend("loky"):
            inds    = np.array_split(np.arange(shape[0]), self.n_jobs)
            jobs    = [joblib.delayed(single_run)(i) for i in inds]

            outputs = self.JoblibParallel(jobs)
            AGN     = 0

            assert np.concatenate(outputs).size == shape[0], "Number of outputs doesn't match number of shells"

            for o in outputs:
                b, e  = np.min(o), np.max(o)
                rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_agnshell_{b}_{e}.npy'
                file  = np.load(rpath, mmap_mode = 'r')
                AGN += file

                os.remove(rpath)
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return AGN



class BaseA15LuminosityFunction:

    model_band = [2.0, 10.0] #in keV
    
    def __init__(self):
        
        #A cache for storing CDFs for sampling
        self.sampling_cache = {}
    
    def evaluate(self, Lx, z):

        Lr   = Lx / self.Lstar(z)
        phi  = self.K(z) / (np.power(Lr, self.gamma1(z)) + np.power(Lr, self.gamma2(z)))

        return phi
    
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
    
    def integrateN(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        return self._integrate(z, 0, Lmin, Lmax, nL)
    
    def integrateL(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        return self._integrate(z, 1, Lmin, Lmax, nL)
    
    def integrateL2(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        return self._integrate(z, 2, Lmin, Lmax, nL)
    
    def _determine_Lmin(self, z, convergence = 1e-3, Lmin = 1e30, Lmax = 1e60):

        Lin  = np.geomspace(Lmin, Lmax, 300)
        Lsum = np.array([self.integrateL(z, L, Lmax) for L in Lin])
        res  = 1 - Lsum / Lsum[0] #The first entry should be the most complete integral

        msk     = np.diff(res, prepend = -1) != 0
        Lchoice = np.interp(convergence, res[msk], Lin[msk])

        return Lchoice


    def sample(self, z, Nsample, rng, Lmin, Lmax, nL = 1000):

        log10L_rvs = self._cached_interpolate(z, Lmin, Lmax, nL)(rng.uniform(0, 1, size = Nsample))

        return np.power(10, log10L_rvs) 
    
    def rvs2Luminosity(self, z, Nsample, rvs, Lmin, Lmax, nL = 1000):

        log10L_rvs = self._cached_interpolate(z, Lmin, Lmax, nL)(rvs)

        return np.power(10, log10L_rvs) 
    
    
    def _cached_interpolate(self, z, Lmin, Lmax, nL = 1000):

        hashkey = (z, Lmin, Lmax, nL)

        if hashkey not in self.sampling_cache.keys():
            L          = np.geomspace(Lmin, Lmax, nL)
            log10L     = np.log10(L)
            dn_dlog10L = self.evaluate(L, z)

            #Subtract off so the first cumulative probability is 0
            cumulative = (np.cumsum(dn_dlog10L) - dn_dlog10L[0]) / np.sum(dn_dlog10L[1:])
            
            #And need a mask to make sure we don't get non-bijective functions when
            #inverting the relationship.
            safemsk    = np.diff(cumulative, prepend = -1) != 0

            self.sampling_cache[hashkey] = interpolate.PchipInterpolator(cumulative[safemsk], log10L[safemsk], extrapolate = False)

        return self.sampling_cache[hashkey]
    
    
    def Lstar(self, z): pass
    def K(self, z): pass
    def gamma1(self, z): pass
    def gamma2(self, z): pass
    

class A15Unabsorbed(BaseA15LuminosityFunction):

    def Lstar(self, z):     return np.power(10, 43.56 + 0.32*zeta(z) + 0.32*zeta(z)**2 - 0.12*zeta(z)**3)
    def K(self, z):         return np.power(10, -5.21 + 0.72*zeta(z) - 0.26*zeta(z)**2)
    def gamma1(self, z):    return np.power(10, -0.44 - 0.52*zeta(z))
    def gamma2(self, z):    return 2.32


class A15Absorbed(BaseA15LuminosityFunction):

    def Lstar(self, z):     return np.power(10, 43.06 + 0.98*zeta(z) - 0.14*zeta(z)**2 + 0.01*zeta(z)**3)
    def K(self, z):         return np.power(10, -4.48 + 0.76*zeta(z) - 0.37*zeta(z)**2)
    def gamma1(self, z):    return np.power(10, -0.28 - 0.28*zeta(z))
    def gamma2(self, z):    return 2.33


class A15ComptonThick(A15Absorbed):

    beta_Cthick = 0.34
    def K(self, z): return self.beta_Cthick * super().K(z)


class A15Galaxies(BaseA15LuminosityFunction):

    def evaluate(self, Lx, z):

        A     = np.power(10, -3.59)
        alpha = 0.81
        beta  = 2.66
        zc    = 0.82
        Lstar = np.power(10, 41.12 + beta * np.log10(1 + min(z, zc)))

        Lr   = Lx / Lstar
        phi  = A * np.power(Lr, -alpha) * np.exp(-Lr)

        return phi


class A15Combined(BaseA15LuminosityFunction):

    def __init__(self):
        pass

    def evaluate(self, Lx, z):
        return (A15Absorbed().evaluate(Lx, z) + 
                A15Unabsorbed().evaluate(Lx, z) + 
                A15ComptonThick().evaluate(Lx, z) + 
                A15Galaxies().evaluate(Lx, z))


class BaseIR:

    def __init__(self, ref_bandpass, obs_bandpass):

        self.ref_bandpass = ref_bandpass
        self.obs_bandpass = obs_bandpass

        self.Emin         = min(ref_bandpass.E.min(), obs_bandpass.E.min())
        self.Emax         = max(ref_bandpass.E.max(), obs_bandpass.E.max())
        self.NE           = max(ref_bandpass.E.size,  obs_bandpass.E.size)
        self.Erange       = np.linspace(self.Emin, self.Emax, self.NE)

    def spectra(self, E_keV_rest, z):
        raise NotImplementedError("Implement a spectra routine. Are you using a Base class?")

    def evaluate(self, z):
        
        z      = np.atleast_1d(z).astype(float)
        result = np.array([self.eval_single(i) for i in z])

        if result.size == 1: result = result[0]

        return result

    def eval_single(self, z):
        
        E      = self.Erange
        Erest  = E * (1 + z)
        rband  = self.ref_bandpass.kernel(E)
        oband  = self.obs_bandpass.kernel(E)

        numerator   = np.trapz(self.spectra(Erest, z) * oband / Erest, E)
        denominator = np.trapz(self.spectra(E, z) * rband, E)

        assert denominator >= 0, f"Normalizing by {denominator} in eval_single at z = {z}. This redshift has zero flux for your energy range."
        corr   = numerator / denominator

        return corr
    

class A15UnabsorbedIR(BaseIR):

    def spectra(self, E_keV_rest, z): 
        return np.power(E_keV_rest, -0.9)
    

class A15AbsorbedIR(BaseIR):

    def spectra(self, E_keV_rest, z): 

        plaw  = np.power(E_keV_rest, -0.9)
        sigm  = 1 / (1 + np.exp(-(E_keV_rest - 4.0)/0.5))
        low   = 1e-2
        trunc = low + (1 - low) * sigm
        final = plaw * trunc

        return final
    

class A15GalaxiesIR(A15UnabsorbedIR):
    pass

class A15ComptonThickIR(A15AbsorbedIR):
    pass


class CRDensity:

    def __init__(self, Luminosity, InstrumentResponse):

        #Put objects in lists so this class can iterate over
        #multiple different components instead of just one.
        if not isinstance(Luminosity, (list, tuple)):
            Luminosity = [Luminosity,]
        if not isinstance(InstrumentResponse, (list, tuple)):
            InstrumentResponse = [InstrumentResponse,]

        self.Luminosity         = Luminosity
        self.InstrumentResponse = InstrumentResponse

    def evaluate(self, z):

        z = np.atleast_1d(z).astype(float)
        o = np.zeros_like(z)

        for z_i in range(o.size):
            for L, I in zip(self.Luminosity, self.InstrumentResponse):
            
                #Luminosity is in ergs, rest of our model is in keV.
                o[z_i] += L.integrateL(z[z_i]) * I.evaluate(z[z_i]) / kev2ergs 
            
            #Comoving to physical density. Keep 1 factor as comoving since we'll integrate over dchi
            o[z_i] *= (1 + z[z_i])**2 

        if o.size == 1: o = o[0]

        #Convert from 1/Mpc^3 to 1/cm^2/Mpc
        #We keep the last 1/Mpc cause we'll integrate along the LoS.
        o *= 1/Mpc2cm**2
        
        return o



class A15CRDensity(CRDensity):

    def __init__(self, Bandpass):

        ref     = A15Unabsorbed().model_band
        x       = np.linspace(ref[0]/2, ref[1]*2, 300)
        y       = ((x > ref[0]) & (x < ref[1])).astype(float)
        a       = EnergyBandPass(x, y)
        b       = Bandpass

        self.Luminosity         = [A15Unabsorbed(), A15Absorbed(), A15ComptonThick(), A15Galaxies()]
        self.InstrumentResponse = [A15UnabsorbedIR(a, b), A15AbsorbedIR(a, b), A15ComptonThickIR(a, b), A15UnabsorbedIR(a, b)]