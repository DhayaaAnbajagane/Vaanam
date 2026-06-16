import numpy as np
from scipy import interpolate
import os

from ..SED import ModifiedBlackBody, PowerLaw, Uniform, tSZ
from ..constants import Tcmb


__all__ = ['Cls', 'Component', 'CMBLensedTemperatureP18', 'kSZG15', 'tSZG15', 'InfraredPoissonG15', 
           'InfraredClusteredG15', 'RadioG15']

class Cls:
    """
    Class for holding Cls. You can pass tabulated vals during init,
    then we interpolate them, or pass in a function that takes in ell
    and returns Cls
    """
    
    def __init__(self, function = None, ell = None, Cls = None):
        
        self.function = function

        if (ell is not None) & (Cls is not None):
            self.function = interpolate.PchipInterpolator(ell, Cls, extrapolate = False)

    def eval(self, ell):
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            return self.function(ell)
    
    def eval_Dl(self, ell): 
        return self.eval(ell) * ell * (ell + 1) / (2 * np.pi)


class Component:

    Cls, SED = None, None

    def power(self, ell, nu, nu2 = None):

        nu2 = nu2 if nu2 is not None else nu
        return self.Cls.eval(ell) * self.SED.eval(nu) * self.SED.eval(nu2)
    
    def powermatrix(self, ell, nu):

        nu  = np.atleast_1d(nu)
        Cls = np.zeros([nu.size, nu.size, ell.size])
        for i in range(nu.size):
            for j in range(nu.size):
                Cls[i, j] = self.power(ell, nu[i], nu[j])
        
        return Cls
    

class CMBLensedTemperatureP18(Component):
    
    def Cl_func(ell): 
        F   = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/Planck18_Theory.txt'))
        F[:, 1] /= F[:, 0] * (F[:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F   = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = Uniform()


class kSZG15(Component):

    def Cl_func(ell): 
        F = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/G15_kSZ_Theory.txt'))
        F[1:, 1] /= F[1:, 0] * (F[1:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = Uniform()


class tSZG15(Component):

    def Cl_func(ell): 
        F = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/G15_tSZ_Theory.txt'))
        F[1:, 1] /= F[1:, 0] * (F[1:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F[:,1]   *= 4.38**2
        F = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = tSZ() 
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency
    

class InfraredPoissonG15(Component):
    Cls = Cls(function = lambda ell : 9.16 * (ell/3000)**2 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = ModifiedBlackBody(beta = 1.505, T = 20)
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency

class InfraredClusteredG15(Component):
    Cls = Cls(function = lambda ell :  3.46 * (ell/3000)**0.8 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = ModifiedBlackBody(beta = 2.510, T = 20)
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency

class RadioG15(Component):
    Cls = Cls(function = lambda ell : 1.06 * (ell/3000)**2 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = PowerLaw(alpha = -0.6)
    SED = SED / SED.eval(150.5 * 1e9) #Normalize to G15 frequency