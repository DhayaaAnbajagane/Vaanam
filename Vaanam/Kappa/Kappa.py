"""
Born-approximation convergence maps from density shells.

:class:`MakeKappaShells` computes the convergence for each source shell,
:class:`MakeKappaMap` for a single source plane such as the last scattering surface, and
:class:`MakeKappaBins` combines convergence shells into tomographic bins.
:class:`MakeMapFromCat` pixelizes a galaxy-shape catalog into ellipticity maps.
"""

import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
from astropy import constants as const
from astropy import units as u
import joblib, os, gc


from ..utils import MakeTomographicBins, BaseMemmapParallel

__all__ = ['MakeKappaShells', 'MakeKappaMap', 'MakeKappaBins', 'MakeMapFromCat']


def kappa_prefactor(H0, om0, length_unit='Mpc'):
    r"""
    Compute the cosmological prefactor of the weak-lensing convergence kernel.

    Parameters
    ----------
    H0 : astropy.units.Quantity
        Hubble constant with units convertible to inverse time.
    om0 : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    length_unit : str, optional
        Length unit used for the returned prefactor. The speed of light is
        converted to ``length_unit`` per second.

    Returns
    -------
    float
        Convergence prefactor
        :math:`3\Omega_{\mathrm{m}}H_0^2/(2c^2)` in inverse-square
        ``length_unit``.
    """
    bit_with_units = H0.to(u.s ** -1)/const.c.to(str(length_unit + '/s'))

    return (3/2 * om0 * bit_with_units * bit_with_units).value


class MakeKappaShells(BaseMemmapParallel):
    r"""
    Generate curved-sky weak-lensing convergence shells from density shells.

    The convergence for each source shell is obtained by integrating all
    foreground density shells against the discrete lensing-efficiency kernel.
    Independent source shells are processed in parallel using a temporary
    memory-mapped copy of the input density shells.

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
        :math:`w(a) = w_0 + w_a(1-a)`.
    z_bin_edges : array_like
        Redshift edges defining the radial density shells.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used to store temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which arrays are memory mapped by joblib.
    verbose : int, optional
        Verbosity level passed to the parallel executor.

    Attributes
    ----------
    cosmo_fiducial : astropy.cosmology.Flatw0waCDM
        Fiducial cosmology used to convert redshift into comoving distance.
    comoving_edges : numpy.ndarray
        Comoving radial positions of the shell edges, in Mpc.
    z_center : numpy.ndarray
        Redshifts associated with the inner radial boundaries of the shells.
    kappa_pref_evaluated : float
        Cosmological prefactor of the convergence kernel, in
        :math:`\mathrm{Mpc}^{-2}`.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):
        r"""
        Initialize the convergence-shell generator.

        This constructs the fiducial cosmology, converts the supplied redshift
        edges to comoving distances, assigns each shell the redshift of its
        inner radial boundary, and precomputes the cosmological convergence
        prefactor.

        Parameters
        ----------
        OmegaM : float
            Present-day matter density parameter,
            :math:`\Omega_{\mathrm{m}}`.
        h : float
            Dimensionless Hubble parameter.
        w0 : float
            Present-day dark-energy equation-of-state parameter.
        wa : float
            Evolution parameter of the CPL dark-energy equation of state.
        z_bin_edges : array_like
            Redshift edges defining the density shells. The expected number of
            shells is ``len(z_bin_edges) - 1``.
        n_jobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all available
            CPUs.
        tmp_path : str, optional
            Directory used for temporary memory-mapped arrays.
        max_nbytes : int or str, optional
            Size threshold above which arrays are memory mapped by joblib.
        verbose : int, optional
            Verbosity level passed to the parallel executor.
        """

        self.cosmo_fiducial = Flatw0waCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        #The redshift of the shell is still set to the left edge, which corresponds
        #to the radial surface at which the lightcone is constructed usually
        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        z_center        = reverse_interp(comoving_edges[:-1])

        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        self.kappa_pref_evaluated = kappa_prefactor(self.cosmo_fiducial.H0, self.cosmo_fiducial.Om0, length_unit = 'Mpc')
        
        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)
        
        
    def process(self, density_shells):
        r"""
        Integrate density shells into cumulative convergence shells.

        For each source-shell index :math:`i`, all density shells from the
        observer through that source distance are summed using the discretized
        lensing kernel

        .. math::

            \kappa_i(\hat{\mathbf{n}}) =
            \frac{3\Omega_{\mathrm{m}}H_0^2}{2c^2}
            \sum_{j \leq i} \Delta\chi_j
            \frac{\chi_j(\chi_{s,i}-\chi_j)}
            {\chi_{s,i}a_j}
            \delta_j(\hat{\mathbf{n}}).

        Parameters
        ----------
        density_shells : array_like
            Matter-density contrast shells with shape ``(n_shells, ...)``. The
            first axis must follow the ordering of ``self.comoving_edges``.

        Returns
        -------
        kappa : numpy.ndarray
            Cumulative convergence shells with the same shape as
            ``density_shells``. Entry ``i`` corresponds to sources at the outer
            radial boundary of shell ``i``.

        Notes
        -----
        The input array is written to a temporary ``.npy`` file in
        ``self.tmp_path`` and loaded with memory mapping by each worker. The
        temporary file is removed after processing.
        """
        
        shape = density_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, density_shells); del density_shells; gc.collect()

        def single_run(i):
            r"""Compute one cumulative convergence shell."""
            
            tmp_edges       = self.comoving_edges[:i + 2] #Select up to index i and then one more
            dr_array        = tmp_edges[1:] - tmp_edges[:-1]
            comoving_max    = tmp_edges[-1]
            comoving_centre = 0.5*(tmp_edges[:-1] + tmp_edges[1:])
            a_center        = 1/(1 + self.z_center[:i + 1])

            #Lensing efficiency kernel
            comoving_prefactors = dr_array * (comoving_max - comoving_centre) * comoving_centre / (comoving_max * a_center)
            comoving_prefactors *= self.kappa_pref_evaluated
            
            K = 0
            d = np.load(path, mmap_mode = 'r')
            for i in range(dr_array.size):
                K += comoving_prefactors[i]*d[i]

            return i, K

        
        with joblib.parallel_backend("loky"):            
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(shape[0])]

            outputs = self.JoblibParallel(jobs)
            kappa   = [0] * len(outputs)

            for o in outputs: kappa[o[0]] = o[1]
            
            kappa   = np.array(kappa)
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return kappa
    

class MakeKappaMap(object):
    r"""
    Born-approximation convergence for a single source plane.

    Intended for CMB lensing, where the source is the last scattering surface
    and the density shells (e.g. simulated shells followed by those from
    :class:`ConditionalLognormalShells`) extend up to it. The convergence is

    .. math::

        \kappa(\hat{\mathbf{n}}) =
        \frac{3\Omega_{\mathrm{m}}H_0^2}{2c^2}
        \sum_j \Delta\chi_j\,
        \frac{\chi_j(\chi_s-\chi_j)}{\chi_s\,a_j}\,
        \delta_j(\hat{\mathbf{n}}),

    with :math:`\chi_j` the comoving centre of shell :math:`j`, as in
    :class:`MakeKappaShells`.

    Parameters
    ----------
    OmegaM, h, w0, wa : float
        Cosmological parameters, as in :class:`MakeKappaShells`.
    z_bin_edges : array_like
        Redshift edges of the density shells. The last edge cannot lie beyond
        the source.
    z_source : float, optional
        Source redshift. Defaults to last scattering, :math:`z_* = 1100`.
    z_shell : {'inner', 'center'} or array_like, optional
        Redshift used for :math:`a_j`. ``'inner'`` matches
        :class:`MakeKappaShells`; ``'center'`` is appropriate for shells
        generated from theory spectra. See
        :func:`Vaanam.Kappa.RayTracing.shell_redshifts`.

    Attributes
    ----------
    weights : numpy.ndarray
        Lensing weight of each shell.
    """

    def __init__(self, OmegaM, h, w0, wa, z_bin_edges, z_source = 1100., z_shell = 'inner'):

        from .RayTracing import shell_redshifts

        self.cosmo_fiducial = Flatw0waCDM(H0 = h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = np.asarray(z_bin_edges, dtype = np.float64)
        self.z_source       = z_source

        assert self.z_bin_edges[-1] <= z_source, "Density shells cannot extend beyond the source"

        z = np.expm1(np.linspace(0, np.log1p(max(self.z_bin_edges)), 5000)) #uniform in ln(1 + z), keeps chi(z) strictly increasing
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(self.z_bin_edges).value
        comoving_centre = 0.5 * (comoving_edges[1:] + comoving_edges[:-1])
        chi_s           = self.cosmo_fiducial.comoving_distance(z_source).value
        a_shell         = 1 / (1 + shell_redshifts(self.z_bin_edges, comoving_edges, reverse_interp, z_shell))

        self.weights = (kappa_prefactor(self.cosmo_fiducial.H0, self.cosmo_fiducial.Om0, length_unit = 'Mpc')
                        * np.diff(comoving_edges) * comoving_centre * (chi_s - comoving_centre) / (chi_s * a_shell))


    def process(self, density_shells):
        r"""
        Sum the density shells with their lensing weights.

        Parameters
        ----------
        density_shells : array_like or iterable
            Overdensity maps ordered as ``z_bin_edges``: an array of shape
            ``(n_shells, n_pix)`` or an iterable yielding one map per shell
            (e.g. a generator), so the shells need not be held in memory.

        Returns
        -------
        kappa : numpy.ndarray
            Convergence map.
        """

        kappa, n = 0, 0
        for n, d in enumerate(density_shells):
            kappa = kappa + self.weights[n] * np.asarray(d, dtype = np.float64)

        assert n + 1 == self.weights.size, f"Expected {self.weights.size} shells, got {n + 1}"

        return kappa


class MakeKappaBins(MakeTomographicBins):
    r"""
    Combine convergence shells into source-redshift tomographic bins.

    This class uses the binning machinery implemented by
    :class:`MakeTomographicBins` without changing its weighting or projection
    behavior.
    """

    def process(self, kappa_shells):
        r"""
        Project convergence shells into configured tomographic bins.

        Parameters
        ----------
        kappa_shells : array_like
            Convergence shells to be combined by the parent tomographic-binning
            implementation.

        Returns
        -------
        array_like
            Tomographically binned convergence maps returned by
            :meth:`MakeTomographicBins.process`.
        """

        return super().process(kappa_shells)


class MakeMapFromCat(object):
    r"""
    Pixelize a curved-sky galaxy-shape catalog into HEALPix maps.

    Catalog positions are assigned to HEALPix pixels and their ellipticity
    components are averaged using optional per-object weights. Randomly rotated
    shape maps can be generated for shape-noise realizations.

    Parameters
    ----------
    ra : array_like
        Right ascension or longitude of each object, in degrees.
    dec : array_like
        Declination or latitude of each object, in degrees.
    e1, e2 : array_like
        Ellipticity components for each object.
    w : array_like, optional
        Per-object weights. Equal weights are used when ``None``.
    NSIDE : int, optional
        HEALPix resolution parameter.

    Attributes
    ----------
    pix : numpy.ndarray
        HEALPix pixel index of each catalog object.
    unique_pix : numpy.ndarray
        Pixel indices containing at least one catalog object.
    n_map : numpy.ndarray
        Weighted number-count map.
    mask_sims : numpy.ndarray
        Boolean mask selecting pixels with nonzero total weight.
    """

    def __init__(self, ra, dec, e1, e2, w = None, NSIDE = 1024):
        r"""
        Initialize the catalog pixelization and weighted-count map.

        Parameters
        ----------
        ra : array_like
            Right ascension or longitude of each object, in degrees.
        dec : array_like
            Declination or latitude of each object, in degrees.
        e1, e2 : array_like
            Ellipticity components for each object.
        w : array_like, optional
            Per-object weights. When ``None``, all objects receive unit weight.
        NSIDE : int, optional
            HEALPix resolution parameter.
        """

        self.NSIDE = NSIDE
        self.pix = hp.ang2pix(self.NSIDE, ra, dec, lonlat = True)
        
        self.unique_pix, self.idx_rep = np.unique(self.pix, return_inverse=True)
        del ra, dec
        
        self.n_map = np.zeros(hp.nside2npix(self.NSIDE))
        self.n_map[self.unique_pix] += np.bincount(self.idx_rep, weights = w)
        
        if w is None: w = 1
        
        self.w = w
        
        #Only select pixels where we have at least a single galaxy
        #Rest will have zero ellipticity by default
        self.mask_sims = self.n_map != 0.

        self.e1 = e1
        self.e2 = e2


    def process(self, seed, norand = False):
        r"""
        Construct weighted HEALPix maps of the ellipticity components.

        Parameters
        ----------
        seed : int or array_like
            Seed passed to :func:`numpy.random.default_rng` when generating a
            random rotation for each object.
        norand : bool, optional
            If ``True``, pixelize the original ellipticities without random
            rotations.

        Returns
        -------
        e1_map, e2_map : numpy.ndarray
            Weighted mean ellipticity maps. Pixels without catalog objects are
            set to zero.
        """
        
        e1_map    = np.zeros(hp.nside2npix(self.NSIDE))
        e2_map    = np.zeros(hp.nside2npix(self.NSIDE))
        
        if norand == True:
            e1, e2 = self.e1, self.e2
        else:
            rot_angle = np.random.default_rng(seed).random(self.e1.size)*2*np.pi
            e1, e2    = self.rotate_ellipticities(self.e1, self.e2, rot_angle)
        
        #Math for getting the weighted shape average per pixel
        e1_map[self.unique_pix] += np.bincount(self.idx_rep, weights = e1 * self.w)
        e2_map[self.unique_pix] += np.bincount(self.idx_rep, weights = e2 * self.w)
        e1_map[self.mask_sims]   = e1_map[self.mask_sims]/(self.n_map[self.mask_sims])
        e2_map[self.mask_sims]   = e2_map[self.mask_sims]/(self.n_map[self.mask_sims])
        
        return e1_map, e2_map
    

    def rotate_ellipticities(self, e1, e2, rot_angle):
        """
        Random rotate ellipticities e1 and e2 over
        angles given in `rot_angle`, which is in
        units of radians
        """
        #Rotate galaxy shapes randomly
        cos = np.cos(rot_angle)
        sin = np.sin(rot_angle)
        e1_new = + e1 * cos + e2 * sin
        e2_new = - e1 * sin + e2 * cos
        return e1_new, e2_new
