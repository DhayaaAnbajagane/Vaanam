"""
Shell-dependent angular transfer functions applied to density shells.

:class:`TransferFunc` interpolates a transfer function tabulated in redshift and multipole,
and :class:`TransferMap` filters each shell with it and sums the results into one map.
"""

import numpy as np
import healpy as hp
from scipy import interpolate
from astropy.cosmology import Flatw0waCDM
from astropy import units as u
import joblib, os, gc

from .Base import BaseMemmapParallel
from . import sht
from scipy.integrate import trapezoid

__all__ = ['TransferFunc', 'TransferMap']

class TransferFunc:

    r"""
    Interpolate a redshift- and multipole-dependent transfer function.

    Parameters
    ----------
    ell : array_like
        Multipoles at which the transfer function is tabulated.
    z : array_like
        Redshifts at which the transfer function is tabulated.
    T_ell : array_like
        Transfer-function values with shape ``(len(z), len(ell))``.

    Attributes
    ----------
    interp : scipy.interpolate.RegularGridInterpolator
        Interpolator over redshift and multipole.
    z_range : numpy.ndarray
        Minimum and maximum tabulated redshift.
    l_range : numpy.ndarray
        Minimum and maximum tabulated multipole.
    """


    def __init__(self, ell, z, T_ell):

        r"""
        Initialize the transfer-function interpolator.

        Parameters
        ----------
        ell : array_like
            Tabulated multipoles.
        z : array_like
            Tabulated redshifts.
        T_ell : array_like
            Transfer-function grid ordered as ``(z, ell)``.
        """

        
        self.interp  = interpolate.RegularGridInterpolator((z, ell), T_ell, bounds_error = False, fill_value = 0)
        self.z_range = np.array([np.min(z), np.max(z)])
        self.l_range = np.array([np.min(ell), np.max(ell)])

    def eval(self, ell, z_min, z_max):

        r"""
        Evaluate the transfer function averaged over a redshift interval.

        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the transfer function.
        z_min : float
            Lower boundary of the averaging interval.
        z_max : float
            Upper boundary of the averaging interval.

        Returns
        -------
        Tell : numpy.ndarray
            Redshift-averaged transfer function evaluated at ``ell``.

        Notes
        -----
        The redshift average uses 100 uniformly spaced samples and trapezoidal
        integration. Values outside the interpolation domain are set to zero.
        """


        ell  = np.atleast_1d(ell)
        z_in = np.linspace(z_min, z_max, 100)
        pts  = np.stack(np.meshgrid(z_in, ell, indexing='ij'), axis=-1).reshape(-1, 2)
        Tell = self.interp(pts).reshape(z_in.size, ell.size)
        Tell = trapezoid(Tell, z_in, axis = 0) / (z_max - z_min)

        return Tell
        

class TransferMap(BaseMemmapParallel):

    r"""
    Apply a shell-dependent angular transfer function and sum the result.

    Each shell is transformed to spherical-harmonic space, multiplied by the
    transfer function averaged over that shell and by its comoving radial
    width, transformed back to a HEALPix map, and added to the output field.

    Parameters
    ----------
    TransferFunc : object
        Object exposing an ``eval(ell, z_min, z_max)`` method.
    OmegaM : float
        Present-day matter density parameter, :math:`\Omega_{\mathrm{m}}`.
    h : float
        Dimensionless Hubble parameter.
    w0 : float
        Constant dark-energy equation-of-state parameter.
    wa : float
        Evolution parameter in the CPL dark-energy equation of state,
        :math:`w(a) = w_0 + w_a(1-a)`.
    z_bin_edges : array_like
        Redshift boundaries of the input radial shells.
    n_jobs : int, optional
        Number of parallel workers.
    tmp_path : str, optional
        Directory used for temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which joblib memory maps arrays.
    verbose : int, optional
        Verbosity level passed to joblib.

    Attributes
    ----------
    T_ell : object
        Transfer-function evaluator.
    cosmo_fiducial : astropy.cosmology.FlatwCDM
        Fiducial cosmology used to compute shell distances.
    delta_chi : numpy.ndarray
        Comoving radial width of each shell, in Mpc.
    comoving_edges : numpy.ndarray
        Comoving shell boundaries, in Mpc.
    z_center : numpy.ndarray
        Redshift at the central comoving radius of each shell.
    """


    def __init__(self, TransferFunc, OmegaM, h, w0, wa, z_bin_edges, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):    

        r"""
        Initialize the harmonic-space transfer-map operator.

        Parameters
        ----------
        TransferFunc : object
            Transfer-function evaluator with an ``eval`` method.
        OmegaM : float
            Present-day matter density parameter.
        h : float
            Dimensionless Hubble parameter.
        w0 : float
            Constant dark-energy equation-of-state parameter.
        wa : float
            Evolution parameter in the CPL dark-energy equation of state,
            :math:`w(a) = w_0 + w_a(1-a)`.
        z_bin_edges : array_like
            Redshift boundaries of the input shells.
        n_jobs : int, optional
            Number of parallel workers.
        tmp_path : str, optional
            Directory used for temporary memory-mapped arrays.
        max_nbytes : int or str, optional
            Joblib memory-mapping threshold.
        verbose : int, optional
            Joblib verbosity level.
        """

        
        self.T_ell = TransferFunc
        
        self.cosmo_fiducial = Flatw0waCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0, wa = wa)
        self.z_bin_edges    = z_bin_edges

        z = np.linspace(min(self.z_bin_edges), max(self.z_bin_edges), 10_000)
        d = self.cosmo_fiducial.comoving_distance(z).value
        reverse_interp  = interpolate.CubicSpline(d, z)

        comoving_edges  = self.cosmo_fiducial.comoving_distance(z_bin_edges).value
        comoving_center = (comoving_edges[1:] + comoving_edges[:-1])/2
        z_center        = reverse_interp(comoving_center) #Get redshift at the central radius of each radial shell

        self.delta_chi      = np.diff(comoving_edges)
        self.comoving_edges = comoving_edges
        self.z_center       = z_center

        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    def process(self, X):

        r"""
        Filter each radial shell and sum the resulting sky maps.

        Parameters
        ----------
        X : array_like
            HEALPix shell maps with shape ``(n_shells, n_pixels)``. The first
            axis must correspond to consecutive intervals in
            ``self.z_bin_edges``.

        Returns
        -------
        field : numpy.ndarray
            Sum of the transfer-filtered shell maps.

        Notes
        -----
        For shell :math:`i`, the harmonic coefficients are multiplied by

        .. math::

            \Delta\chi_i\,\overline{T}_\ell(z_i,z_{i+1}),

        where :math:`\Delta\chi_i` is the comoving shell width.
        """

        
        shape = X.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        lmax  = 3 * hp.npix2nside(X.shape[1]) - 1
        ells  = np.arange(lmax + 1)

        np.save(path, X); del X; gc.collect()
        backend = sht.get_backend() #Worker processes do not inherit the backend, so pass it on

        def single_run(i):
            X = np.load(path, mmap_mode = 'r')
            t = self.T_ell.eval(ells, self.z_bin_edges[i], self.z_bin_edges[i+1]) * self.delta_chi[i]
            with sht.use_backend(backend):
                X = sht.map2alm(X[i])
                hp.almxfl(X, t, inplace = True)
                X = sht.alm2map(X, hp.npix2nside(shape[1]))

            return i, X

        
        with joblib.parallel_backend("loky"):            
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(shape[0])]

            outputs = self.JoblibParallel(jobs)
            field   = 0.0

            for o in outputs: field += o[1]
            
            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)

        return field
    