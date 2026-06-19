import numpy as np
from scipy import interpolate
from astropy.cosmology import FlatwCDM
from astropy import units as u
import joblib, os, gc

from ...utils import BaseMemmapParallel


flux2mJy = 1.0502650402891524e-19 * 1e3

class MakeRadioLuminosity(BaseMemmapParallel):

    r"""
    Generate multifrequency radio-source intensity maps from density shells.
    
    Low-occupancy shells use explicit Poisson source catalogs, while high-occupancy shells use a luminosity-moment field approximation.
    """
    def __init__(self, RadioFuncs, out_frequencies, OmegaM, h, w0, z_bin_edges, 
                 mask_threshold = np.inf, mask_freq_ind = 0, seed = None, method_swap_threshold = 50, 
                 use_abundance_match = False, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):


        r"""
        Initialize the radio-source map generator.
        
        Parameters
        ----------
        RadioFuncs : sequence
            Radio luminosity-function models to simulate.
        out_frequencies : array_like
            Output observing frequencies in Hz.
        OmegaM : float
            Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
        h : float
            Dimensionless Hubble parameter.
        w0 : float
            Constant dark-energy equation-of-state parameter.
        z_bin_edges : array_like
            Redshift boundaries of the radial shells.
        mask_threshold : float, optional
            Flux threshold used to mask bright sources.
        mask_freq_ind : int, optional
            Frequency index at which the masking threshold is applied.
        seed : int, optional
            Random-number seed.
        method_swap_threshold : float, optional
            Expected sources per pixel above which the field method is used.
        use_abundance_match : bool, optional
            Whether to abundance-match luminosity to local density.
        n_jobs : int, optional
            Number of parallel workers.
        tmp_path : str, optional
            Directory used for temporary memory-mapped arrays.
        max_nbytes : int or str, optional
            Joblib memory-mapping threshold.
        verbose : int, optional
            Parallel-execution verbosity.
        """
        self.cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)
        self.z_bin_edges    = z_bin_edges
        self.RadioFuncs     = RadioFuncs
        self.out_freqs      = out_frequencies
        self.seed           = seed

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_center) #Get redshift at the central radius of each radial shell

        self.comoving_edges = comoving_edges
        self.delta_chi      = comoving_edges[1:] - comoving_edges[:-1]
        self.z_center       = z_center
        self.comoving_cen   = comoving_center

        self.mask_threshold = mask_threshold
        self.mask_freq_ind  = mask_freq_ind

        #At what number counts per pixel do we swap to a field-based method
        #instead of a catalog-based one
        self.method_swap_threshold = method_swap_threshold

        #Should we abundance match the Lx samples using the local density
        self.use_abundance_match   = use_abundance_match

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    def process(self, density_shells):
        

        r"""
        Convert density shells into multifrequency radio intensity maps.
        
        Parameters
        ----------
        density_shells : array_like
            Matter-density shells with shape ``(n_shells, n_pixels)``.
        
        Returns
        -------
        RAD : numpy.ndarray
            Multifrequency radio intensity maps.
        
        Notes
        -----
        Low-occupancy shells are populated with explicit Poisson source catalogs. High-occupancy shells use the first two luminosity moments and an effective Poisson density.
        """
        shape = density_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells); del density_shells; gc.collect()

        inseeds = np.random.default_rng(self.seed).integers(0, 2**60, 10)
        seeds_a = np.random.default_rng(inseeds[0]).integers(0, 2**60, shape[0])
        seeds_b = np.random.default_rng(inseeds[1]).integers(0, 2**60, shape[0])

        SAVEINT = np.random.randint(2**60)

        def single_run(i_array):


            r"""
            Process a subset of radial shells and write a partial radio map.
            
            Parameters
            ----------
            i_array : array_like
                Indices of shells assigned to this worker.
            
            Returns
            -------
            i_array : numpy.ndarray
                Processed shell indices identifying the partial output.
            """
            d     = np.load(path, mmap_mode = 'r')

            i_beg = np.min(i_array)
            i_end = np.max(i_array)

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_radioshell_{i_beg}_{i_end}.npy'
            np.save(rpath, np.zeros([len(self.out_freqs), d.shape[1]], dtype = float))
            rhoL  = np.load(rpath, mmap_mode = 'r+')
            
            for i in i_array:
                
                #Generate two seeds for each shell. First is for poisson sampling
                #the field, and second is for poisson sampling the Luminosity
                rng_a = np.random.default_rng(seed = seeds_a[i])
                rng_b = np.random.default_rng(seed = seeds_b[i])

                #Volume factors to use for different things
                V           = 4*np.pi/3* (self.comoving_edges[i+1]**3 - self.comoving_edges[i]**3)
                Area        = shape[1] #In units of pixel counts
                pixsr       = 4 * np.pi / shape[1] #sr per pixel
                Normfactor  = 1/(4*np.pi * self.comoving_cen[i]**2 * (1 + self.z_center[i])) * flux2mJy / pixsr #Flux2mJy

                    
                #Generate one seed per Luminosity Source Sample since we can have multiple
                seed_Lsamp  = rng_b.integers(0, 2**60, len(self.RadioFuncs),)

                #Loop over all the different components.
                for L, seed_Li in zip(self.RadioFuncs, seed_Lsamp):

                    n_3D = L.number_density(self.z_center[i])
                    N_2D = n_3D * V / Area
                    beff = np.clip(L.bias_effective(self.z_center[i]), 0, 2) #Don't let it go crazy....
                    
                    #For each luminosity sample, generate a seed per healpixel.
                    #We HAVE to do this to ensure noise is highly correlated across realizations.
                    #To be memory efficient, we generate the seed once at a time.
                    Lrng = np.random.default_rng(seed = seed_Li)

                    #If we have too few objects per pixel, then use a standard poisson-sampling technique
                    if N_2D < self.method_swap_threshold:
                        Nrad = N_2D * (1 + beff * d[i])
                        Nobs = rng_a.poisson(np.clip(Nrad, 0, None)) #Clipping so negative tails don't mess with expansion
                            
                        del Nrad; gc.collect()
                        if np.sum(Nobs) == 0: continue
                        
                        inds_array = np.array_split(np.arange(Nobs.size), 20)
                        for inds in inds_array:
                            hpix = np.repeat(inds, Nobs[inds])
                            Lrvs = L.sample(self.z_center[i], self.out_freqs, hpix.size, rng_b, L.Lmin, Lmax = 1e35)
                            Lrvs = np.atleast_2d(Lrvs)

                            Lthresh    = L.SToLuminosity(self.mask_threshold, self.z_center[i])
                            mask       = Lrvs[:, self.mask_freq_ind] < Lthresh
                            Lrvs       = Lrvs[mask]
                            hpix       = hpix[mask]

                            if self.use_abundance_match:
                                #Abundance match so higher luminosity appears in higher density regions
                                pass
                            
                            for f_i in range(self.out_freqs.size):
                                rhoL[f_i] += np.bincount(hpix, weights = Lrvs[:, f_i], minlength = Nobs.size) * Normfactor

                        del hpix, Lrvs, Nobs; gc.collect()

                    
                    #Let's use a moment-expansion method to handle the uncertainties
                    else:
                        Lmax  = L.L151_from_S(self.mask_threshold, self.z_center[i])
                        Lmean = L.integrateL(self.z_center[i],  L.Lmin, Lmax, 1000)
                        Lvar  = L.integrateL2(self.z_center[i], L.Lmin, Lmax, 1000)
                        n_eff = n_3D * Lmean**2 / Lvar
                        n_eff = n_eff * V / Area
                        Nrad  = n_eff * (1 + beff * d[i])
                        rhoP  = Lmean * rng_a.poisson(np.clip(Nrad, 0, None)) / n_eff; del Nrad; gc.collect()

                        freq = np.concatenate([[L.model_frequency], self.out_freqs]) #Append ref frequency, used to scale other fluxes
                        Lrvs = L.sample(self.z_center[i], freq, 100_000, rng_b, L.Lmin, Lmax = 1e35)
                        fsed = np.average(Lrvs[:, 1:] / Lrvs[:, [0]], axis = 0) #Use average SED to represent the sample
                        for f_i in range(self.out_freqs.size):
                            rhoL[f_i] += rhoP * fsed[f_i] * Normfactor
                        
                        del rhoP; gc.collect()

            return i_array


        with joblib.parallel_backend("loky"):
            inds    = np.array_split(np.arange(shape[0]), self.n_jobs)
            jobs    = [joblib.delayed(single_run)(i) for i in inds]

            outputs = self.JoblibParallel(jobs)
            RAD     = 0

            assert np.concatenate(outputs).size == shape[0], "Number of outputs doesn't match number of shells"

            for o in outputs:
                b, e  = np.min(o), np.max(o)
                rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_radioshell_{b}_{e}.npy'
                file  = np.load(rpath, mmap_mode = 'r')
                RAD += file

                os.remove(rpath)
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return RAD