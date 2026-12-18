"""
Rotations and Gaussian random fields on HEALPix maps.

:func:`rotate_map` and :func:`rotate_like_des` rotate full-sky maps, :class:`RotateMaps`
generates many rotated realizations in parallel, and :class:`MakeGaussMaps` draws correlated
or independent Gaussian fields from angular power spectra.
"""

import numpy as np
import healpy as hp
import joblib

from ..utils.Base import BaseMemmapParallel
from . import sht


__all__ = ['RotateMaps', 'rotate_like_des', 'rotate_map', 'MakeGaussMaps']

class RotateMaps(BaseMemmapParallel):

    r"""
    Generate multiple rotated realizations of a collection of sky maps.

    A user-supplied rotation function is evaluated independently for each
    requested rotation index using the parallel memory-mapping configuration
    inherited from :class:`BaseMemmapParallel`.

    Parameters
    ----------
    rotator : callable
        Function with signature ``rotator(shells, rotation_index)``.
    Nrots : int
        Number of rotated map sets to generate.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used by joblib for temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which joblib memory maps arrays.
    verbose : int, optional
        Verbosity level passed to joblib.

    Attributes
    ----------
    rotator : callable
        Rotation function applied to the input maps.
    Nrots : int
        Number of requested rotations.
    """


    def __init__(self, rotator, Nrots, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        '''
        rotator: function that takes maps and an index for rotation number
        '''

        n_jobs = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()

        super().__init__(n_jobs, tmp_path, max_nbytes,  verbose)

        self.rotator = rotator
        self.Nrots   = Nrots


    def process(self, shells):

        r"""
        Apply the configured rotation function for every rotation index.

        Parameters
        ----------
        shells : array_like
            Input maps with shape ``(n_maps, n_pixels)``.

        Returns
        -------
        rot_maps : numpy.ndarray
            Rotated maps with shape ``(Nrots, n_maps, n_pixels)`` and
            ``float32`` dtype.
        """


        def single_run(i):

            return i, self.rotator(shells, i)

        with joblib.parallel_backend("loky"):
            jobs      = [joblib.delayed(single_run)(i) for i in range(self.Nrots)]
            outputs   = self.JoblibParallel(jobs)
            rot_maps  = np.zeros([self.Nrots, shells.shape[0], shells.shape[1]], dtype = np.float32)
            for o in outputs: rot_maps[o[0], :] = o[1]

        return rot_maps
    
def rotate_map(maps, rot_angles, nside, flip=False):

    r"""
    Rotate full-sky HEALPix maps by remapping pixel indices.

    Parameters
    ----------
    maps : array_like
        HEALPix maps with shape ``(n_maps, n_pixels)``.
    rot_angles : array_like
        Euler rotation angles passed to :class:`healpy.rotator.Rotator`, in
        degrees.
    nside : int
        HEALPix resolution parameter of the maps.
    flip : bool, optional
        If ``True``, additionally reflect the transformed colatitude through
        :math:`\theta \rightarrow \pi - \theta`.

    Returns
    -------
    rot_map : numpy.ndarray
        Rotated maps with the same shape and dtype as ``maps``.

    Notes
    -----
    The operation uses nearest-pixel reassignment rather than harmonic-space
    interpolation.
    """

    
    alpha, delta = hp.pix2ang(nside, np.arange(maps.shape[1]))
    rot = hp.rotator.Rotator(rot=rot_angles, deg=True)
    rot_alpha, rot_delta = rot(alpha, delta)
    if flip:
        rot_i = hp.ang2pix(nside, np.pi - rot_alpha, rot_delta)
    else:
        rot_i = hp.ang2pix(nside, rot_alpha,         rot_delta)
    rot_map = np.zeros_like(maps)
    rot_map[:, rot_i] =  maps[:, np.arange(maps.shape[1])]
    return rot_map

def rotate_like_des(maps, rot_number):

    r"""
    Apply one of four predefined rotations used for DES-like sky coverage.

    Parameters
    ----------
    maps : array_like
        HEALPix maps with shape ``(n_maps, n_pixels)``.
    rot_number : int
        Rotation selector. Supported values are ``0``, ``1``, ``2``, and
        ``3``. A value of ``0`` leaves the maps unchanged.

    Returns
    -------
    maps : numpy.ndarray
        Maps after applying the selected rotation.
    """

    
    NSIDE = hp.npix2nside(maps.shape[1])

    if rot_number == 0:
        pass
    elif rot_number == 1:
        maps = rotate_map(maps, [180, 0, 0], NSIDE, flip=False)
    elif rot_number == 2:
        maps = rotate_map(maps, [90, 0, 0],  NSIDE, flip=True)
    elif rot_number == 3:
        maps = rotate_map(maps, [270, 0, 0], NSIDE, flip=True)

    return maps


class MakeGaussMaps:

    r"""
    Generate correlated or independent Gaussian HEALPix random fields.

    The angular power spectra are factorized multipole by multipole to mix
    independent complex Gaussian harmonic modes into fields with the desired
    auto- and cross-spectra.

    Parameters
    ----------
    Cls : array_like
        For correlated fields, an array with shape
        ``(n_maps, n_maps, n_ell)``. For independent fields, an array with
        shape ``(n_maps, n_ell)``.
    NSIDE : int
        HEALPix resolution parameter of the output maps.
    seed : int
        Random-number seed.
    correlated : bool, optional
        Whether ``Cls`` contains a full cross-spectrum matrix.
    lmax : int, optional
        Maximum synthesis multipole. Defaults to ``2 * NSIDE``.

    Attributes
    ----------
    Cls : numpy.ndarray
        Full matrix of auto- and cross-spectra.
    Nmaps : int
        Number of Gaussian fields.
    NSIDE : int
        HEALPix resolution parameter.
    lmax : int
        Maximum synthesis multipole.
    seed : int
        Random-number seed.
    """


    def __init__(self, Cls, NSIDE, seed, correlated = False, lmax = None):

        r"""
        Initialize the Gaussian-map generator.

        Parameters
        ----------
        Cls : array_like
            Auto-spectra or a full matrix of auto- and cross-spectra.
        NSIDE : int
            HEALPix resolution parameter of the output maps.
        seed : int
            Seed for the Gaussian random modes.
        correlated : bool, optional
            Interpret ``Cls`` as a full cross-spectrum matrix when ``True``.
        lmax : int, optional
            Maximum multipole. Defaults to ``2 * NSIDE``.
        """


        if correlated == True:
            assert len(Cls.shape) == 3, "Need to provide matrix of Cls if you want correlations"
        else:
            if len(Cls.shape) == 2: 
                N   = len(Cls)
                Cls = np.einsum('ij,jl,jk -> ikl', np.eye(N), Cls, np.eye(N))
            else:
                assert len(Cls.shape) == 2, "Provide 2D array of Cls (not Matrix) if you don't want correlated Gauss maps"

        self.Cls        = np.array(Cls)
        self.Nmaps      = len(self.Cls)
        self.NSIDE      = NSIDE
        self.lmax       = lmax if lmax is not None else 2*NSIDE
        self.seed       = seed

        if lmax is None: print(f"lmax not provided, defaulting to 2NSIDE = {2*NSIDE}")

    def go(self):

        r"""
        Draw Gaussian harmonic coefficients and synthesize the sky maps.

        Returns
        -------
        maps : numpy.ndarray
            Gaussian HEALPix maps with shape
            ``(self.Nmaps, hp.nside2npix(self.NSIDE))``.

        Notes
        -----
        The generated complex modes are explicitly centered and normalized
        before being mixed. The imaginary component of every :math:`m=0` mode
        is removed to satisfy the reality condition.
        """


        alms_size = hp.sphtfunc.Alm.getsize(lmax = self.lmax)

        T   = np.zeros([self.Nmaps, self.Nmaps, self.lmax + 1])

        #Need to specify the first amplitude before we start
        T[0, 0] = np.sqrt(self.Cls[0, 0])

        #Get alm amplitudes
        for i in range(1, self.Nmaps):
            for j in range(i + 1):

                T[i, j] = self.Cls[i, j] * 1

                for k in range(j): T[i, j] -= T[i, k]*T[j, k]

                T[j, i] = T[i, j] * 1

                with np.errstate(invalid = 'ignore', divide = 'ignore'):
                    if i > j:
                        T[i, j] /= T[j, j]
                    elif i == j:
                        T[i, j] = np.sqrt(T[i, j])
                    else:
                        raise ValueError("Somehow i > j (%d > %d). Should not happen"%(i, j))

        seeds = np.random.default_rng(seed = self.seed).integers(0, 2**63, size = 2)
        real  = np.random.default_rng(seed = seeds[0]).normal(size = alms_size * self.Nmaps)
        imag  = np.random.default_rng(seed = seeds[1]).normal(size = alms_size * self.Nmaps)

        z  = real + 1j*imag
        z  = z.reshape(self.Nmaps, alms_size)
        z -= np.average(z, axis = 1)[:, None] #Force <z> = 0
        z /= np.sqrt(np.average(z * np.conjugate(z), axis = 1))[:, None] #Force <z^2> = 1. This makes real and imag parts have var = 0.5

        alms = np.zeros([self.Nmaps, alms_size], dtype = np.complex128)

        l, m = hp.sphtfunc.Alm.getlm(self.lmax)
        
        for i in range(self.Nmaps):
            for j in range(i + 1):
                alms[i] += hp.sphtfunc.almxfl(z[j], T[i][j])

        alms = np.where(np.isfinite(alms), alms, 0) #Do some cleanup in case some entries were weird
        alms = np.where(m == 0, np.sqrt(2)*alms.real + 0*1j, alms) #zero out the imag part of m = 0 mode. Rescale real part so it compensates for missing imaginary mode.
        maps = np.zeros([self.Nmaps, hp.nside2npix(self.NSIDE)], dtype = np.float64)

        for i in range(self.Nmaps):
            maps[i] = sht.alm2map(alms[i], nside=self.NSIDE, lmax = self.lmax)

        return maps