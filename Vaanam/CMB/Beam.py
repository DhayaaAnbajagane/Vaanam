import numpy as np, copy
from .Noise import NoiseComponent


__all__ = ['Beam', 'UnitBeam', 'ConvolvedCls', 'DeconvolvedCls', 'ChromaticGaussianBeam',
           'BeamPlanck', 'BeamSPT', 'BeamACT', 'BeamSO', 'BeamASO', 'BeamS4Wide',
           'ConvolvedComponent', 'DeconvolvedComponent']


class Beam:
    def __init__(self, scale, mode = 'gaussian'):

        self.mode  = mode
        self.scale = scale * np.sqrt(8 * np.log(2)) 

    def eval(self, ell):
        return np.exp( -self.scale * ell*(ell + 1)/2)
    

class UnitBeam:
    def __init__(self, scale, mode = 'gaussian'):

        self.mode  = mode
        self.scale = scale * np.sqrt(8 * np.log(2)) 

    def eval(self, ell):
        return np.ones_like(ell)

    
        
class ConvolvedCls:

    def __init__(self, Cls, Beam):
        self.Cls  = Cls
        self.Beam = Beam

    def eval(self, ell):
        return self.Cls.eval(ell) * self.Beam.eval(ell)**2
    

class DeconvolvedCls:

    def __init__(self, Cls, Beam):
        self.Cls  = Cls
        self.Beam = Beam

    def eval(self, ell):
        return self.Cls.eval(ell) / self.Beam.eval(ell)**2
    

class ChromaticGaussianBeam:
    bands = None
    scale = None #in arcmin
    
    def __init__(self):

        assert self.bands is not None, "You are using base class. You need to define a class with known bands"
        assert self.scale is not None, "You are using base class. You need to define a class with known scale"

        self.scale_dict = {n:s for n, s in zip(self.bands, self.scale)}


    def get_scale(self, nu):

        nu_label = self.bands[np.argmin(np.abs(nu - self.bands))]
        scale    = self.scale_dict[nu_label] * 1/60 * np.pi/180 / np.sqrt(8 * np.log(2)) 

        return scale


    def power(self, ell, nu, nu2 = None):

        nu2 = nu2 if nu2 is not None else nu
        s1  = self.get_scale(nu)
        s2  = self.get_scale(nu2)
        
        B_ell = np.exp( -(s1**2 + s2**2) * ell*(ell + 1)/2)

        return B_ell
    

    def powermatrix(self, ell, nu):

        nu  = np.atleast_1d(nu)
        ell = np.atleast_1d(ell)

        B_ell = np.zeros([nu.size, nu.size, ell.size])
        for n_i in range(nu.size):
            for n_j in range(nu.size):

                s1 = self.get_scale(nu[n_i])
                s2 = self.get_scale(nu[n_j])

                B_ell[n_i, n_j] = np.exp( -(s1**2 + s2**2) * ell*(ell + 1)/2)

        return B_ell
    

    def __add__(self, other):

        assert isinstance(other, ChromaticGaussianBeam), f"Can only add ChromaticGaussianBeam with itself. You added a {type(other)} object"

        self.bands      = np.concatenate([self.bands, other.bands])
        self.scale      = np.concatenate([self.scale, other.scale])
        self.scale_dict = self.scale_dict | other.scale_dict

        return copy.deepcopy(self)
    
    __radd__ = __add__


class BeamPlanck(ChromaticGaussianBeam):
    bands = np.array([100,  143,  217,  353,  545]) * 1e9 
    scale = np.array([9.69, 7.30, 5.02, 4.94, 4.83]) #in arcmin
    
class BeamSPT(ChromaticGaussianBeam):
    bands = np.array([90,  150, 220]) * 1e9
    scale = np.array([1.7, 1.2, 1.0]) #in arcmin

class BeamACT(ChromaticGaussianBeam):
    bands = np.array([90,  150, 220]) * 1e9
    scale = np.array([2.1, 1.4, 1.0]) #in arcmin

class BeamSO(ChromaticGaussianBeam):
    bands = np.array([30,  40,  90,  150, 220, 270]) * 1e9
    scale = np.array([7.4, 5.1, 2.2, 1.4, 1.0, 0.9]) #in arcmin

class BeamASO(ChromaticGaussianBeam):
    bands = np.array([27,  39,  93,  145, 225, 280]) * 1e9
    scale = np.array([7.4, 5.1, 2.2, 1.4, 1.0, 0.9]) #in arcmin

class BeamS4Wide(ChromaticGaussianBeam):
    bands = np.array([30,  40,  90,  150, 220, 270]) * 1e9
    scale = np.array([7.3, 5.5, 2.3, 1.5, 1.0, 0.8]) #in arcmin


class ConvolvedComponent:

    def __init__(self, Component, ChromaticBeam):
        self.Component     = Component
        self.ChromaticBeam = ChromaticBeam

    def power(self, ell, nu, nu2 = None):

        if isinstance(self.Component, NoiseComponent):
            return self.Component.power(ell, nu, nu2) #Noise already has beam in it
        else:
            return self.ChromaticBeam.power(ell, nu, nu2) * self.Component.power(ell, nu, nu2)
        
    def powermatrix(self, ell, nu):

        if isinstance(self.Component, NoiseComponent):
            return self.Component.powermatrix(ell, nu, nu) #Noise already has beam in it
        else:
            return self.ChromaticBeam.powermatrix(ell, nu, nu) * self.Component.powermatrix(ell, nu, nu)
        


class DeconvolvedComponent(ConvolvedComponent):
    
    def power(self, ell, nu, nu2 = None):

        if isinstance(self.Component, NoiseComponent):
            return 1/self.ChromaticBeam.power(ell, nu, nu2) * self.Component.power(ell, nu, nu2) #Noise already has beam in it
        else:
            return self.Component.power(ell, nu, nu2)
        
    
    def powermatrix(self, ell, nu):

        if isinstance(self.Component, NoiseComponent):
            return 1/self.ChromaticBeam.powermatrix(ell, nu) * self.Component.powermatrix(ell, nu) #Noise already has beam in it
        else:
            return self.Component.powermatrix(ell, nu)