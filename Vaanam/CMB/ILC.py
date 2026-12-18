"""
Harmonic-space internal linear combination (ILC) component separation.

:class:`BaseILC` builds the multifrequency covariance from a beam model and a set of sky and
noise components. :class:`MinVarILC` computes minimum-variance weights that preserve a
target SED, and :class:`MVtSZMaker` specializes this to the thermal-SZ signal.
"""

import numpy as np
import healpy as hp
from scipy import linalg

from .constants import Tcmb
from .Beam import DeconvolvedComponent, UnitBeam
from .Noise import NoiseComponent
from .SED import tSZ
from ..utils import sht

__all__ = ['BaseILC', 'MinVarILC', 'MVtSZMaker']

class BaseILC:

    r"""
    Base class for harmonic-space internal linear combination methods.
    
    Parameters
    ----------
    Beam : object
        Chromatic beam model defining the observing bands.
    Components : sequence
        Sky and noise components contributing to the multifrequency
        covariance.
    lmax : int
        Maximum multipole used by the covariance and map filtering.
    frequencies : array_like
        Observing frequencies in Hz.
    """

    def __init__(self, Beam, Components, lmax, frequencies):

        r"""
        Initialize the multifrequency component and beam model.
        
        Parameters
        ----------
        Beam : object
            Instrument beam model.
        Components : sequence
            Astrophysical and instrumental components.
        lmax : int
            Maximum harmonic multipole.
        frequencies : array_like
            Observing frequencies in Hz.
        """
        
        self.Beam       = Beam
        self.Components = [self._deconvolve_component(c, Beam) for c in Components]
        self._OComp     = Components
        self.lmax       = lmax
        self.freq       = frequencies

        self.Nfreq      = len(self.freq)
        self.Ncomp      = len(self.Components)


    def _deconvolve_component(self, c, Beam):

        r"""
        Wrap a component with the appropriate beam deconvolution.
        
        Parameters
        ----------
        c : object
            Astrophysical or noise component.
        Beam : object
            Instrument beam model.
        
        Returns
        -------
        component : DeconvolvedComponent
            Beam-deconvolved component wrapper. Astrophysical components
            use a unit beam because they are not instrument-convolved at
            this stage.
        """

        if isinstance(c, NoiseComponent):
            return DeconvolvedComponent(c, Beam)
        else:
            return DeconvolvedComponent(c, UnitBeam)
        

    def gen_weights(self, target_SED):

        r"""
        Generate multipole-dependent ILC weights.
        
        Parameters
        ----------
        target_SED : object
            Spectral energy distribution of the component to preserve.
        
        Raises
        ------
        NotImplementedError
            Always raised by the base class.
        """
        raise NotImplementedError("You are using a Base Class which does not define gen_weights") 
    
    
    def gen_covariance(self):

        r"""
        Build the total multifrequency harmonic covariance.
        
        Returns
        -------
        Cov : numpy.ndarray
            Covariance with shape
            ``(n_frequency, n_frequency, lmax + 1)``.
        
        Notes
        -----
        Monopole and dipole entries remain zero because components are
        evaluated only for :math:`\ell \geq 2`.
        """

        assert self.Ncomp == len(self.Components), ("The number of components has changed from initialization."
                                                    "If you updated self.Components then update self.Ncomp as well")
        
        Cov = np.zeros([self.Nfreq, self.Nfreq, self.lmax + 1])
        ell = np.arange(2, self.lmax + 1)
        for n in range(self.Ncomp):
            comp = self.Components[n]
            comp = comp.powermatrix(ell, self.freq)

            Cov[..., 2:] += comp

        return Cov
    

    def go(self, Maps, **wgt_kwargs):

        r"""
        Apply ILC weights to multifrequency HEALPix maps.
        
        Parameters
        ----------
        Maps : array_like
            Input maps with shape ``(n_frequency, n_pixel)``.
        **wgt_kwargs
            Arguments forwarded to :meth:`gen_weights`.
        
        Returns
        -------
        Maps : numpy.ndarray
            Single component-separated HEALPix map.
        
        Raises
        ------
        AssertionError
            If the number of input maps does not match the configured
            frequencies or if ``lmax`` is too small for the map resolution.
        """

        assert len(Maps) == self.Nfreq, f"Running ILC with {self.Nfreq} but only {len(Maps)} provided."
        NSIDE = hp.npix2nside(Maps.shape[1]); assert self.lmax >= 2*NSIDE, f"You must set lmax ({self.lmax}) >= NSIDE ({NSIDE})" 
        Maps  = [sht.map2alm(m, lmax = self.lmax) for m in Maps] #Step 1: Map to alms
        wgts  = self.gen_weights(**wgt_kwargs) #Step 1: Make weights per ell per frequency

        Maps  = [hp.almxfl(m, w) for m, w in zip(Maps, wgts)] #Step 2: Add ell-dep, freq-dep weights to maps
        Maps  = np.sum(Maps, axis = 0) #Step 3: sum alms together (equivalent to summing real-space maps together)
        Maps  = sht.alm2map(Maps, NSIDE, lmax = self.lmax) #Step 4: Convert to real-space

        return Maps #This is just a single map :P


class MinVarILC(BaseILC):

    r"""
    Minimum-variance internal linear combination estimator.
    
    The estimator preserves a target spectral energy distribution
    while minimizing variance under the modeled multifrequency
    covariance.
    """

    def gen_weights(self, target_SED):

        r"""
        Compute minimum-variance weights for a target SED.
        
        Parameters
        ----------
        target_SED : object
            Object exposing ``eval(frequency)`` for the component to
            preserve.
        
        Returns
        -------
        wgts : numpy.ndarray
            Weight array with shape ``(n_frequency, lmax + 1)``.
        """

        C = self.gen_covariance()
        a = target_SED.eval(self.freq)

        #Transpose just to do inv on all lmax arrays at once
        C_inv = np.array([self._safe_pinv(c) for c in C.T]).T

        num   = np.einsum("ijl, j -> il", C_inv, a)
        denom = np.einsum("i, ijl, j -> l", a, C_inv, a)

        wgts  = num/np.where(denom != 0, denom, np.inf)[None, :]

        return wgts
    
    
    def gen_Nell(self, target_SED):

        r"""
        Evaluate the residual angular power spectrum of the ILC map.
        
        Parameters
        ----------
        target_SED : object
            Spectral energy distribution of the preserved component.
        
        Returns
        -------
        Nell : numpy.ndarray
            Residual power spectrum through ``self.lmax``.
        """

        C = self.gen_covariance()
        w = self.gen_weights(target_SED)

        Nell = np.einsum("il, ijl, jl -> l", w, C, w)
        
        return Nell
    

    def _fast_gen_Nell(self, target_SED):

        r"""
        Evaluate the minimum residual spectrum without forming weights.
        
        Parameters
        ----------
        target_SED : object
            Spectral energy distribution of the preserved component.
        
        Returns
        -------
        Nell : numpy.ndarray
            Minimum-variance residual power spectrum.
        """

        C = self.gen_covariance()
        a = target_SED.eval(self.freq)

        #Transpose just to do inv on all lmax arrays at once
        C_inv = np.array([self._safe_pinv(c) for c in C.T]).T

        denom = np.einsum("i, ijl, j -> l", a, C_inv, a)
        Nell  = 1/np.where(denom != 0, denom, np.inf)

        return Nell

    
    def _safe_pinv(self, Cell):
        """
        Return C^{-1} using diagonal normalization:

            C = D R D
            C^{-1} = D^{-1} R^{-1} D^{-1}
        """

        if np.all(Cell) == 0:
            return Cell

        diag = np.diag(Cell)

        if not np.all(diag > 0): raise ValueError("Provided Cell has negative or zero diagonals. Not a physical matrix.")

        Dinv = 1.0 / np.sqrt(diag)

        R     = Cell * Dinv[:, None] * Dinv[None, :]
        R_inv = linalg.pinv(R)
        C_inv = Dinv[:, None] * R_inv * Dinv[None, :]

        return C_inv

    
    

class MVtSZMaker(MinVarILC):

    r"""
    Minimum-variance thermal-SZ map maker.
    
    Subclasses provide class-level ``Beam`` and ``Components`` models.
    The preserved response is the nonrelativistic thermal-SZ SED
    expressed in CMB temperature units.
    """

    def __init__(self, lmax):

        r"""
        Initialize a survey-specific thermal-SZ ILC.
        
        Parameters
        ----------
        lmax : int
            Maximum multipole used for covariance construction and map
            filtering.
        """
        
        super().__init__(Beam = self.Beam, Components = self.Components, lmax = lmax, frequencies = self.Beam.bands)

    #Need to put CMB in microkelvin, so times 1e6
    def gen_weights(self, *args, **kwargs): 
        r"""
        Compute minimum-variance weights that preserve thermal SZ.

        Returns
        -------
        wgts : numpy.ndarray
            Frequency- and multipole-dependent ILC weights.
        """
        
        return super().gen_weights(tSZ() * Tcmb * 1e6)
    
    def gen_Nell(self, *args, **kwargs):    
        r"""
        Compute the residual power spectrum of the thermal-SZ ILC.

        Returns
        -------
        Nell : numpy.ndarray
            Residual angular power spectrum.
        """
        
        return super().gen_Nell(tSZ() * Tcmb * 1e6)

    