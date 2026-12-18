"""
Reduced-shear corrections and band-limiting of convergence shells.

:class:`MakeReducedShearShells` applies reduced-shear and magnification-like corrections to
each shell in map space, and :class:`MakeBandLimitedShells` replaces each shell by its
band-limited HEALPix reconstruction.
"""

from ..utils import BaseMemmapParallel, kappa_to_shear, shear_to_kappa, sht
import numpy as np, healpy as hp
import joblib
import gc, os

__all__ = ['MakeReducedShearShells', 'MakeBandLimitedShells']

class MakeReducedShearShells(BaseMemmapParallel):
    r"""
    Apply reduced-shear and magnification-like corrections to convergence shells.

    Each E-mode convergence shell is transformed to shear, corrected in map
    space, and transformed back to convergence. The implemented shear
    correction is

    .. math::

        \gamma_{\mathrm{corr}}
        = \gamma\,\frac{1+q\kappa}{1-\kappa},

    where the denominator is the full reduced-shear correction and the
    numerator allows an additional term proportional to convergence.

    Parameters
    ----------
    q_mag : float or array_like, optional
        Coefficient :math:`q` of the magnification-like correction. A scalar is
        applied to every shell; an array must contain one value per shell.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used to store temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which arrays are memory mapped by joblib.
    verbose : int, optional
        Verbosity level passed to the parallel executor.

    Notes
    -----
    The input convergence is treated as a pure E-mode field, with the input
    B-mode set to zero. Only the E-mode convergence reconstructed after the
    correction is returned.
    """

    def __init__(self, q_mag = 0, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):
        '''
        Compute reduced shear as, gamma --> gamma/(1 + q*kappa). Altering q allows one to implement
        effects like magnification, which also go as a*kappa.
        '''
        
        self.q = q_mag
        
        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    
    def process(self, kappa_shells):
        r"""
        Apply the reduced-shear correction independently to each shell.

        Parameters
        ----------
        kappa_shells : array_like
            Curved-sky convergence maps with shape ``(n_shells, n_pix)``.

        Returns
        -------
        kappa : numpy.ndarray
            Corrected E-mode convergence shells with the same shape as
            ``kappa_shells``.

        Notes
        -----
        The input shells are written to a temporary memory-mapped array. Each
        corrected shell is also saved temporarily before being assembled into
        the returned array.
        """
        
        
        #Check if input q is consistent with shells
        if isinstance(self.q, (float, int),):
            self.q = np.ones(kappa_shells.shape[0]) * self.q
        elif isinstance(self.q, (list, np.ndarray),):
            assert kappa_shells.shape[0] == len(self.q), "The number of shells is different from number of q values"

        shape = kappa_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, kappa_shells); del kappa_shells; gc.collect()

        SAVEINT = np.random.randint(2**60)

        def add_RS(i):
            r"""Correct one shell and save its reconstructed E-mode map."""
            
            #Always use Emode = kappa, and Bmode = 0
            k      = np.load(path, mmap_mode = 'r')[i]
            g1, g2 = kappa_to_shear(k, np.zeros_like(k, dtype = float))
            
            #First piece is the (linear order) magnification term and the second piece is
            #the fully non-linear reduced shear effect.
            g1 *= (1 + self.q[i] * k) / (1 - k)
            g2 *= (1 + self.q[i] * k) / (1 - k)

            kappa = shear_to_kappa(g1, g2)

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{i}.npy'
            np.save(rpath, kappa[0])
            
            return i

        
        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(add_RS)(i) for i in np.arange(shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            kappa   = np.zeros(shape, dtype = float)
            for o in outputs: 
                rpath    = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{o}.npy'
                kappa[o] = np.load(rpath, mmap_mode = 'r')
                os.remove(rpath)

            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)
        
        return kappa
    

class MakeBandLimitedShells(BaseMemmapParallel):
    r"""
    Replace curved-sky shells by their HEALPix band-limited reconstructions.

    Each input map is transformed to spherical-harmonic coefficients with
    :func:`healpy.map2alm` and synthesized back to a map with
    :func:`healpy.alm2map`. This removes map structure outside the harmonic
    band represented by the transform at the input HEALPix resolution.

    Notes
    -----
    Parallel execution and temporary memory-mapped storage are provided by
    :class:`BaseMemmapParallel`.
    """
    
    def process(self, kappa_shells):
        r"""
        Band-limit each convergence shell through harmonic analysis and synthesis.

        Parameters
        ----------
        kappa_shells : array_like
            Curved-sky scalar maps with shape ``(n_shells, n_pix)``. Each map
            must contain a valid number of HEALPix pixels.

        Returns
        -------
        kappa : numpy.ndarray
            Harmonic-space reconstructed maps with the same shape as
            ``kappa_shells``.

        Notes
        -----
        Pixel weights are used in the spherical-harmonic analysis. The output
        ``NSIDE`` is inferred separately from the pixel count of each shell.
        """
        
        
        shape = kappa_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, kappa_shells); del kappa_shells; gc.collect()

        SAVEINT = np.random.randint(2**60)
        backend = sht.get_backend() #Worker processes do not inherit the backend, so pass it on

        def add_RS(i):
            r"""Band-limit one shell and save the reconstructed map."""
            
            #Always use Emode = kappa, and Bmode = 0
            k      = np.load(path, mmap_mode = 'r')[i]
            with sht.use_backend(backend):
                alm    = sht.map2alm(k)
                m_band = sht.alm2map(alm, nside = hp.npix2nside(k.size))
            rpath  = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{i}.npy'
            np.save(rpath, m_band)
            
            return i

        
        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(add_RS)(i) for i in np.arange(shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            kappa   = np.zeros(shape, dtype = float)
            for o in outputs: 
                rpath    = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{o}.npy'
                kappa[o] = np.load(rpath, mmap_mode = 'r')
                os.remove(rpath)

            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)
        
        return kappa