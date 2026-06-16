import numpy as np
import healpy as hp
from scipy import linalg

from .constants import Tcmb
from .Beam import DeconvolvedComponent, UnitBeam
from .Noise import NoiseComponent
from .SED import tSZ

class BaseILC:

    def __init__(self, Beam, Components, lmax, frequencies):
        
        self.Beam       = Beam
        self.Components = [self._deconvolve_component(c, Beam) for c in Components]
        self._OComp     = Components
        self.lmax       = lmax
        self.freq       = frequencies

        self.Nfreq      = len(self.freq)
        self.Ncomp      = len(self.Components)


    def _deconvolve_component(self, c, Beam):

        if isinstance(c, NoiseComponent):
            return DeconvolvedComponent(c, Beam)
        else:
            return DeconvolvedComponent(c, UnitBeam)
        

    def gen_weights(self, target_SED):
        raise NotImplementedError("You are using a Base Class which does not define gen_weights") 
    
    
    def gen_covariance(self):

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

        assert len(Maps) == self.Nfreq, f"Running ILC with {self.Nfreq} but only {len(Maps)} provided."
        NSIDE = hp.npix2nside(Maps.shape[1]); assert self.lmax >= 2*NSIDE, f"You must set lmax ({self.lmax}) >= NSIDE ({NSIDE})" 
        Maps  = [hp.map2alm(m, lmax = self.lmax, use_pixel_weights = True) for m in Maps] #Step 1: Map to alms
        wgts  = self.gen_weights(**wgt_kwargs) #Step 1: Make weights per ell per frequency

        Maps  = [hp.almxfl(m, w) for m, w in zip(Maps, wgts)] #Step 2: Add ell-dep, freq-dep weights to maps
        Maps  = np.sum(Maps, axis = 0) #Step 3: sum alms together (equivalent to summing real-space maps together)
        Maps  = hp.alm2map(Maps, NSIDE, lmax = self.lmax) #Step 4: Convert to real-space

        return Maps #This is just a single map :P


class MinVarILC(BaseILC):

    def gen_weights(self, target_SED):

        C = self.gen_covariance()
        a = target_SED.eval(self.freq)

        #Transpose just to do inv on all lmax arrays at once
        C_inv = np.array([self._safe_pinv(c) for c in C.T]).T

        num   = np.einsum("ijl, j -> il", C_inv, a)
        denom = np.einsum("i, ijl, j -> l", a, C_inv, a)

        wgts  = num/np.where(denom != 0, denom, np.inf)[None, :]

        return wgts
    
    
    def gen_Nell(self, target_SED):

        C = self.gen_covariance()
        w = self.gen_weights(target_SED)

        Nell = np.einsum("il, ijl, jl -> l", w, C, w)
        
        return Nell
    

    def _fast_gen_Nell(self, target_SED):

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

    def __init__(self, lmax):
        
        super().__init__(Beam = self.Beam, Components = self.Components, lmax = lmax, frequencies = self.Beam.bands)

    #Need to put CMB in microkelvin, so times 1e6
    def gen_weights(self, *args, **kwargs): return super().gen_weights(tSZ() * Tcmb * 1e6)
    def gen_Nell(self, *args, **kwargs):    return super().gen_Nell(tSZ() * Tcmb * 1e6)
    