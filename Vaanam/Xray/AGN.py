"""
X-ray luminosity functions of AGN and galaxies, and the count-rate maps they give.

The Aird et al. (2015) luminosity functions (:class:`A15Unabsorbed`,
:class:`A15Absorbed`, :class:`A15ComptonThick`, :class:`A15Galaxies`) are paired
with luminosity-to-count-rate conversions in an observed band
(:class:`A15UnabsorbedIR` and related classes) through :class:`CRDensity` or
:class:`A15CRDensity`. :class:`MakeAGNCountRate` uses these to make AGN
count-rate maps from density shells.
"""

import numpy as np
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
from astropy import units as u
import joblib, os, gc

from .Bandpass import EnergyBandPass
from ..utils   import BaseMemmapParallel, poisson_sample_fast, keyed_uniform
from scipy.integrate import trapezoid

Mpc2cm   = 3.085677581491367e+22 * 1e2
kev2ergs = 1.60218e-9

def zeta(z):
    """
    Redshift variable in which the A15 luminosity-function parameters are polynomials.

    Parameters
    ----------
    z : float or array_like
        Redshift.

    Returns
    -------
    zeta : float or array_like
        The redshift variable, which is ``z`` itself.

    Notes
    -----
    Using ``z`` here, rather than the :math:`\\zeta = \\log_{10}(1+z)` of
    Aird et al. (2015), is a deliberate choice: it worked better in practice.
    """
    return z


__all__ = [
    "MakeAGNCountRate",
    "BaseA15LuminosityFunction",
    "A15Unabsorbed",
    "A15Absorbed",
    "A15ComptonThick",
    "A15Galaxies",
    "A15Combined",
    "BaseIR",
    "A15UnabsorbedIR",
    "A15AbsorbedIR",
    "A15GalaxiesIR",
    "A15ComptonThickIR",
    "CRDensity",
    "A15CRDensity",
]


class MakeAGNCountRate(BaseMemmapParallel):
    r"""
    Make a map of the X-ray emission from AGN, sampled from density shells.

    In each shell, the mean number of sources per pixel follows from the
    luminosity function of each component of ``RhoEmission``, and the local number
    is modulated by the density contrast with a linear bias,
    :math:`\bar N (1 + b_{\rm AGN}\, \delta)`. Two methods are used, depending on the
    mean number of sources per pixel:

    * Below ``method_swap_threshold``, the number of sources in each pixel is
      Poisson-sampled and each source is given a luminosity drawn from the
      luminosity function. Sources brighter than ``mask_threshold`` are removed.
    * Above it, the summed luminosity in each pixel is drawn from a Poisson
      distribution of effective sources, :math:`n_{\rm eff} = \langle L\rangle^2 /
      \langle L^2 \rangle`, which reproduces the mean and variance of the total
      luminosity. No sources are masked in this case.

    Luminosities are converted to count rates with the instrument response of
    each component, and the contributions of all shells are summed into one map.
    Shells are processed in parallel with memory-mapped arrays.

    Parameters
    ----------
    RhoEmission : CRDensity
        The emission model: an object with lists ``Luminosity`` (luminosity
        functions, e.g. :class:`A15Unabsorbed`) and ``InstrumentResponse``
        (luminosity-to-count-rate conversions, e.g. :class:`A15UnabsorbedIR`),
        one entry per component. See :class:`A15CRDensity`.
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_m`.
    h : float
        Dimensionless Hubble parameter, defined by
        :math:`H_0 = 100h\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`.
    w0 : float
        Constant dark-energy equation-of-state parameter.
    wa : float
        Evolution parameter in the CPL dark-energy equation of state,
        :math:`w(a) = w_0 + w_a(1-a)`.
    z_bin_edges : array_like
        Redshift edges of the density shells. Each shell is evaluated at the
        redshift of its central comoving distance.
    b_AGN : float, optional
        Linear bias of the AGN relative to the matter density.
    seed : int, optional
        Seed for the random number generators. Fixing it makes the output
        reproducible.
    L_min, L_max : float, optional
        Luminosity range, in erg/s, over which the luminosity functions are
        integrated and sampled.
    nL : int, optional
        Number of log-spaced luminosities used in those integrals.
    method_swap_threshold : float, optional
        Mean number of sources per pixel above which the field-based method is
        used instead of sampling individual sources.
    mask_threshold : float, optional
        Sources whose count rate (luminosity times the instrument response,
        divided by :math:`4\pi d_L^2`) is above this value are removed. Only
        applied when individual sources are sampled.
    use_abundance_match : bool, optional
        Assign higher luminosities to denser regions. Not implemented: setting it
        to True raises an error when sources are sampled.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used for temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which joblib memory maps arrays.
    verbose : int, optional
        Verbosity level passed to :class:`joblib.Parallel`.

    Attributes
    ----------
    cosmo_fiducial : astropy.cosmology.Flatw0waCDM
        Cosmology used for distances.
    comoving_edges : numpy.ndarray
        Comoving distances of the shell edges, in Mpc.
    comoving_center : numpy.ndarray
        Central comoving distance of each shell, in Mpc.
    delta_chi : numpy.ndarray
        Comoving thickness of each shell, in Mpc.
    z_center : numpy.ndarray
        Redshift at the central comoving distance of each shell.
    """

    def __init__(self, RhoEmission, OmegaM, h, w0, wa, z_bin_edges, b_AGN = 1, 
                 seed = None, L_min = 1e37, L_max = 1e50, nL = 100, method_swap_threshold = 30,
                 mask_threshold = np.inf, use_abundance_match = False,
                 n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        self.cosmo_fiducial = Flatw0waCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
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

        #Should we abundance match the Lx samples using the local density?
        self.use_abundance_match   = use_abundance_match

        self.L_min = L_min
        self.L_max = L_max
        self.nL    = nL

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)
    
    
    def process(self, density_shells):
        """
        Make the AGN count-rate map from density shells.

        Parameters
        ----------
        density_shells : numpy.ndarray
            Matter density-contrast shells with shape ``(n_shells, n_pixels)``,
            ordered as ``z_bin_edges``.

        Returns
        -------
        agn : numpy.ndarray
            AGN count-rate map with shape ``(n_pixels,)``, summed over all shells.
        """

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
                                raise NotImplemented("use_abundance_match = True, but abundance matching is not implemented")
                            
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
    r"""
    Base class for the X-ray luminosity functions of Aird et al. (2015).

    The luminosity function is a double power law in the 2-10 keV luminosity,

    .. math::

        \frac{d\Phi}{d\log_{10} L_X} = \frac{K(z)}{(L_X/L_*(z))^{\gamma_1(z)} + (L_X/L_*(z))^{\gamma_2(z)}},

    with redshift-dependent parameters given by :meth:`K`, :meth:`Lstar`,
    :meth:`gamma1` and :meth:`gamma2`, which subclasses implement. The class also
    provides moments of the luminosity function and draws luminosities from it.

    The A15 subclasses write these parameters as polynomials in the redshift
    variable ``zeta(z)``. In Vaanam this variable is ``z`` itself rather than the
    :math:`\zeta = \log_{10}(1+z)` of Aird et al. (2015), a deliberate choice that
    worked better in practice.

    Attributes
    ----------
    sampling_cache : dict
        Cached inverse cumulative distributions used for sampling, keyed by
        ``(z, Lmin, Lmax, nL)``.
    """

    #: Rest-frame energy band of the luminosities, in keV.
    model_band = [2.0, 10.0] #in keV

    def __init__(self):

        #A cache for storing CDFs for sampling
        self.sampling_cache = {}

    def evaluate(self, Lx, z):
        """
        Evaluate the luminosity function.

        Parameters
        ----------
        Lx : float or array_like
            Rest-frame 2-10 keV luminosity in erg/s.
        z : float
            Redshift.

        Returns
        -------
        phi : float or numpy.ndarray
            Comoving number density per unit :math:`\\log_{10} L_X`, in Mpc^-3.
        """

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
            out[i] = trapezoid(dphidL * np.power(Lrange, Lpower), log10L)

        if out.size == 1: out = out[0]
        
        return out
    
    def integrateN(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        """
        Number density of sources between two luminosities.

        Parameters
        ----------
        z : float or array_like
            Redshift(s).
        Lmin, Lmax : float, optional
            Luminosity range of the integral, in erg/s.
        nL : int, optional
            Number of log-spaced luminosities used for the integral.

        Returns
        -------
        n : float or numpy.ndarray
            Comoving number density in Mpc^-3, at each redshift.
        """
        return self._integrate(z, 0, Lmin, Lmax, nL)

    def integrateL(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        """
        Luminosity density of sources between two luminosities.

        Parameters are as in :meth:`integrateN`.

        Returns
        -------
        rhoL : float or numpy.ndarray
            Comoving luminosity density, :math:`\\int L_X\\, d\\Phi`, in
            erg s^-1 Mpc^-3, at each redshift.
        """
        return self._integrate(z, 1, Lmin, Lmax, nL)

    def integrateL2(self, z, Lmin = 1e30, Lmax = 1e60, nL = 100):
        """
        Second moment of the luminosity function between two luminosities.

        Parameters are as in :meth:`integrateN`.

        Returns
        -------
        rhoL2 : float or numpy.ndarray
            :math:`\\int L_X^2\\, d\\Phi`, in erg^2 s^-2 Mpc^-3, at each redshift.
        """
        return self._integrate(z, 2, Lmin, Lmax, nL)
    
    def _determine_Lmin(self, z, convergence = 1e-3, Lmin = 1e30, Lmax = 1e60):

        Lin  = np.geomspace(Lmin, Lmax, 300)
        Lsum = np.array([self.integrateL(z, L, Lmax) for L in Lin])
        res  = 1 - Lsum / Lsum[0] #The first entry should be the most complete integral

        msk     = np.diff(res, prepend = -1) != 0
        Lchoice = np.interp(convergence, res[msk], Lin[msk])

        return Lchoice


    def sample(self, z, Nsample, rng, Lmin, Lmax, nL = 1000):
        """
        Draw random luminosities from the luminosity function.

        Parameters
        ----------
        z : float
            Redshift.
        Nsample : int
            Number of luminosities to draw.
        rng : numpy.random.Generator
            Random number generator.
        Lmin, Lmax : float
            Luminosity range to sample, in erg/s.
        nL : int, optional
            Number of log-spaced luminosities used to tabulate the cumulative
            distribution.

        Returns
        -------
        L : numpy.ndarray
            Luminosities in erg/s.
        """

        log10L_rvs = self._cached_interpolate(z, Lmin, Lmax, nL)(rng.uniform(0, 1, size = Nsample))

        return np.power(10, log10L_rvs) 
    
    def rvs2Luminosity(self, z, Nsample, rvs, Lmin, Lmax, nL = 1000):
        """
        Map uniform random numbers to luminosities with the inverse cumulative distribution.

        Same as :meth:`sample`, but with the uniform random numbers supplied by the
        caller, so the luminosity of each source can be tied to a fixed random number.

        Parameters
        ----------
        z : float
            Redshift.
        Nsample : int
            Number of luminosities. Not used; the number is set by ``rvs``.
        rvs : array_like
            Uniform random numbers in [0, 1).
        Lmin, Lmax : float
            Luminosity range to sample, in erg/s.
        nL : int, optional
            Number of log-spaced luminosities used to tabulate the cumulative
            distribution.

        Returns
        -------
        L : numpy.ndarray
            Luminosities in erg/s, one per entry of ``rvs``.
        """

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
    
    
    def Lstar(self, z):
        """Break luminosity :math:`L_*(z)` of the double power law, in erg/s."""
        pass
    def K(self, z):
        """Normalization :math:`K(z)` of the luminosity function, in Mpc^-3."""
        pass
    def gamma1(self, z):
        """Faint-end slope :math:`\\gamma_1(z)` of the double power law."""
        pass
    def gamma2(self, z):
        """Bright-end slope :math:`\\gamma_2(z)` of the double power law."""
        pass


class A15Unabsorbed(BaseA15LuminosityFunction):
    """
    Luminosity function of unabsorbed AGN from Aird et al. (2015).

    The parameters are polynomials in ``zeta(z)``.
    """

    def Lstar(self, z):     return np.power(10, 43.56 + 0.32*zeta(z) + 0.32*zeta(z)**2 - 0.12*zeta(z)**3)
    def K(self, z):         return np.power(10, -5.21 + 0.72*zeta(z) - 0.26*zeta(z)**2)
    def gamma1(self, z):    return np.power(10, -0.44 - 0.52*zeta(z))
    def gamma2(self, z):    return 2.32


class A15Absorbed(BaseA15LuminosityFunction):
    """
    Luminosity function of absorbed (Compton-thin) AGN from Aird et al. (2015).

    The parameters are polynomials in ``zeta(z)``.
    """

    def Lstar(self, z):     return np.power(10, 43.06 + 0.98*zeta(z) - 0.14*zeta(z)**2 + 0.01*zeta(z)**3)
    def K(self, z):         return np.power(10, -4.48 + 0.76*zeta(z) - 0.37*zeta(z)**2)
    def gamma1(self, z):    return np.power(10, -0.28 - 0.28*zeta(z))
    def gamma2(self, z):    return 2.33


class A15ComptonThick(A15Absorbed):
    """
    Luminosity function of Compton-thick AGN from Aird et al. (2015).

    Same as :class:`A15Absorbed`, with the normalization scaled by
    ``beta_Cthick``.
    """

    #: Ratio of the Compton-thick to absorbed normalization.
    beta_Cthick = 0.34
    def K(self, z): return self.beta_Cthick * super().K(z)


class A15Galaxies(BaseA15LuminosityFunction):
    r"""
    X-ray luminosity function of star-forming galaxies from Aird et al. (2015).

    A Schechter function,

    .. math::

        \frac{d\Phi}{d\log_{10} L_X} = A\, (L_X/L_*)^{-\alpha} \exp(-L_X/L_*),

    with :math:`A = 10^{-3.59}\,\mathrm{Mpc^{-3}}`, :math:`\alpha = 0.81`, and
    :math:`\log_{10} L_* = 41.12 + 2.66 \log_{10}(1 + \min(z, 0.82))`. It overrides
    :meth:`evaluate`, so the double power-law parameters are not used.
    """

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
    """
    Sum of the Aird et al. (2015) luminosity functions.

    :meth:`evaluate` returns the sum of :class:`A15Absorbed`,
    :class:`A15Unabsorbed`, :class:`A15ComptonThick` and :class:`A15Galaxies`.
    Sampling is not supported, since no sampling cache is created.
    """

    def __init__(self):
        pass

    def evaluate(self, Lx, z):
        return (A15Absorbed().evaluate(Lx, z) + 
                A15Unabsorbed().evaluate(Lx, z) + 
                A15ComptonThick().evaluate(Lx, z) + 
                A15Galaxies().evaluate(Lx, z))


class BaseIR:
    r"""
    Base class for converting a reference-band luminosity to an observed count rate.

    For a source spectrum :math:`S(E)` (energy per unit energy, in arbitrary
    normalization) defined by :meth:`spectra`, the conversion at redshift
    :math:`z` is

    .. math::

        C(z) = \frac{\int S(E(1+z))\, w_{\rm obs}(E) / [E(1+z)]\, dE}
                    {\int S(E)\, w_{\rm ref}(E)\, dE},

    where :math:`w_{\rm ref}` and :math:`w_{\rm obs}` are the reference and
    observed bandpass kernels. Multiplying a luminosity in the reference band (in
    keV/s) by :math:`C(z)` gives the photon rate in the observed band, weighted by
    the observed kernel (e.g. including the effective area).

    Parameters
    ----------
    ref_bandpass : object
        Rest-frame band in which the luminosity is defined, with an energy grid
        ``E`` in keV and a ``kernel(E)`` method, e.g. an
        :class:`~Vaanam.Xray.Bandpass.EnergyBandPass`.
    obs_bandpass : object
        Observed band, with the same interface, e.g. a response matrix from
        :mod:`Vaanam.Xray.Bandpass`.

    Attributes
    ----------
    Erange : numpy.ndarray
        Linear energy grid in keV used for the integrals, spanning both bands.
    """

    def __init__(self, ref_bandpass, obs_bandpass):

        self.ref_bandpass = ref_bandpass
        self.obs_bandpass = obs_bandpass

        self.Emin         = min(ref_bandpass.E.min(), obs_bandpass.E.min())
        self.Emax         = max(ref_bandpass.E.max(), obs_bandpass.E.max())
        self.NE           = max(ref_bandpass.E.size,  obs_bandpass.E.size)
        self.Erange       = np.linspace(self.Emin, self.Emax, self.NE)

    def spectra(self, E_keV_rest, z):
        """
        Source energy spectrum, implemented by subclasses.

        Parameters
        ----------
        E_keV_rest : array_like
            Rest-frame energies in keV.
        z : float
            Redshift.

        Returns
        -------
        S : numpy.ndarray
            Energy spectrum at each energy, in arbitrary normalization.
        """
        raise NotImplementedError("Implement a spectra routine. Are you using a Base class?")

    def evaluate(self, z):
        """
        Luminosity-to-count-rate conversion at one or more redshifts.

        Parameters
        ----------
        z : float or array_like
            Redshift(s).

        Returns
        -------
        C : float or numpy.ndarray
            Conversion factor at each redshift (see the class description). A
            scalar is returned for a single redshift.
        """

        z      = np.atleast_1d(z).astype(float)
        result = np.array([self.eval_single(i) for i in z])

        if result.size == 1: result = result[0]

        return result

    def eval_single(self, z):
        """
        Luminosity-to-count-rate conversion at a single redshift.

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        C : float
            Conversion factor (see the class description).
        """

        E      = self.Erange
        Erest  = E * (1 + z)
        rband  = self.ref_bandpass.kernel(E)
        oband  = self.obs_bandpass.kernel(E)

        numerator   = trapezoid(self.spectra(Erest, z) * oband / Erest, E)
        denominator = trapezoid(self.spectra(E, z) * rband, E)

        assert denominator >= 0, f"Normalizing by {denominator} in eval_single at z = {z}. This redshift has zero flux for your energy range."
        corr   = numerator / denominator

        return corr
    

class A15UnabsorbedIR(BaseIR):
    """
    Count-rate conversion for unabsorbed sources.

    The spectrum is a power law with photon index 1.9, i.e. an energy spectrum
    :math:`S(E) \\propto E^{-0.9}`. Parameters are as in :class:`BaseIR`.
    """

    def spectra(self, E_keV_rest, z): 
        return np.power(E_keV_rest, -0.9)
    

class A15AbsorbedIR(BaseIR):
    """
    Count-rate conversion for absorbed sources.

    The spectrum is the power law of :class:`A15UnabsorbedIR` multiplied by a
    smooth low-energy cutoff: a logistic function of energy centered at 4 keV with
    a width of 0.5 keV, which suppresses the emission to 1% of the power law at low
    energies. Parameters are as in :class:`BaseIR`.
    """

    def spectra(self, E_keV_rest, z): 

        plaw  = np.power(E_keV_rest, -0.9)
        sigm  = 1 / (1 + np.exp(-(E_keV_rest - 4.0)/0.5))
        low   = 1e-2
        trunc = low + (1 - low) * sigm
        final = plaw * trunc

        return final
    

class A15GalaxiesIR(A15UnabsorbedIR):
    """Count-rate conversion for star-forming galaxies; same spectrum as :class:`A15UnabsorbedIR`."""
    pass

class A15ComptonThickIR(A15AbsorbedIR):
    """Count-rate conversion for Compton-thick AGN; same spectrum as :class:`A15AbsorbedIR`."""
    pass


class CRDensity:
    """
    Mean X-ray count-rate density from one or more source populations.

    Pairs each luminosity function with its luminosity-to-count-rate conversion.
    It is used as the emission model of :class:`MakeAGNCountRate`, and
    :meth:`evaluate` gives the mean count-rate density.

    Parameters
    ----------
    Luminosity : object or list of objects
        Luminosity function(s), e.g. :class:`A15Unabsorbed`.
    InstrumentResponse : object or list of objects
        Luminosity-to-count-rate conversion(s), one per luminosity function, e.g.
        :class:`A15UnabsorbedIR`.

    Attributes
    ----------
    Luminosity : list
        The luminosity functions.
    InstrumentResponse : list
        The count-rate conversions.
    """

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
        """
        Mean count-rate density at one or more redshifts.

        Sums, over all components, the luminosity density
        (:meth:`BaseA15LuminosityFunction.integrateL` with its default limits)
        times the count-rate conversion, and converts the comoving density to a
        physical one in two dimensions, keeping one comoving length so the result
        can be integrated along the line of sight in comoving Mpc.

        Parameters
        ----------
        z : float or array_like
            Redshift(s).

        Returns
        -------
        rho : float or numpy.ndarray
            Count-rate density in units of the conversion factor times
            cm^-2 Mpc^-1. A scalar is returned for a single redshift.
        """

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
    """
    Count-rate density of the full Aird et al. (2015) model in an observed band.

    Combines the unabsorbed, absorbed and Compton-thick AGN and the star-forming
    galaxy luminosity functions with their count-rate conversions. The reference
    band is a top-hat over the 2-10 keV model band.

    Parameters
    ----------
    Bandpass : object
        Observed band, with an energy grid ``E`` in keV and a ``kernel(E)`` method,
        e.g. a response matrix from :mod:`Vaanam.Xray.Bandpass`.
    """

    def __init__(self, Bandpass):

        ref     = A15Unabsorbed().model_band
        x       = np.linspace(ref[0]/2, ref[1]*2, 300)
        y       = ((x > ref[0]) & (x < ref[1])).astype(float)
        a       = EnergyBandPass(x, y)
        b       = Bandpass

        self.Luminosity         = [A15Unabsorbed(), A15Absorbed(), A15ComptonThick(), A15Galaxies()]
        self.InstrumentResponse = [A15UnabsorbedIR(a, b), A15AbsorbedIR(a, b), A15ComptonThickIR(a, b), A15UnabsorbedIR(a, b)]