"""
Analytic multifrequency power-spectrum templates for the CMB and its foregrounds.

Each :class:`Component` pairs an angular power spectrum (:class:`Cls`) with an SED to give
cross-frequency spectra. The templates are the Planck 2018 lensed CMB temperature spectrum
(:class:`CMBLensedTemperatureP18`) and the George et al. kSZ, tSZ, Poisson and clustered
infrared, and radio foregrounds.
"""

import numpy as np
from scipy import interpolate
import os

from ..SED import ModifiedBlackBody, PowerLaw, Uniform, tSZ


__all__ = ['Cls', 'Component', 'CMBLensedTemperatureP18', 'kSZG15', 'tSZG15', 'InfraredPoissonG15', 
           'InfraredClusteredG15', 'RadioG15']

class Cls:
    """
    Class for holding Cls. You can pass tabulated vals during init,
    then we interpolate them, or pass in a function that takes in ell
    and returns Cls
    """
    
    def __init__(self, function = None, ell = None, Cls = None):
        

        r"""
        Initialize a functional or tabulated angular power spectrum.
        
        Parameters
        ----------
        function : callable, optional
            Function used to evaluate the modeled quantity.
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        Cls : array_like, optional
            Tabulated angular power-spectrum values.
        """
        self.function = function

        if (ell is not None) & (Cls is not None):
            self.function = interpolate.PchipInterpolator(ell, Cls, extrapolate = False)

    def eval(self, ell):

        r"""
        Evaluate the angular power spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Angular power spectrum :math:`C_\ell`.
        """
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            return self.function(ell)
    
    def eval_Dl(self, ell): 

        r"""
        Evaluate the bandpower convention D_ell.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Dell : numpy.ndarray
            Bandpower :math:`\ell(\ell+1)C_\ell/(2\pi)`.
        """
        return self.eval(ell) * ell * (ell + 1) / (2 * np.pi)


class Component:


    r"""
    Base class for separable multifrequency sky components.
    
    Derived classes provide class-level ``Cls`` and ``SED`` objects.
    """
    Cls, SED = None, None

    def power(self, ell, nu, nu2 = None):


        r"""
        Evaluate a two-frequency component cross-spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        nu : float or array_like
            Observing frequency or frequencies in Hz.
        nu2 : float, optional
            Second observing frequency in Hz; defaults to ``nu``.
        
        Returns
        -------
        Cell : numpy.ndarray
            Frequency-scaled angular cross-spectrum.
        
        Notes
        -----
        The frequency dependence is assumed to be separable from the angular spectrum.
        """
        nu2 = nu2 if nu2 is not None else nu
        return self.Cls.eval(ell) * self.SED.eval(nu) * self.SED.eval(nu2)
    
    def powermatrix(self, ell, nu):


        r"""
        Construct the full multifrequency component covariance.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        nu : float or array_like
            Observing frequency or frequencies in Hz.
        
        Returns
        -------
        Cls : numpy.ndarray
            Frequency-frequency covariance matrix.
        """
        nu  = np.atleast_1d(nu)
        Cls = np.zeros([nu.size, nu.size, ell.size])
        for i in range(nu.size):
            for j in range(nu.size):
                Cls[i, j] = self.power(ell, nu[i], nu[j])
        
        return Cls
    

class CMBLensedTemperatureP18(Component):
    

    r"""
    Planck 2018 lensed CMB temperature component.
    
    The spectrum is loaded from the packaged Planck 2018 theory table.
    """
    def Cl_func(ell): 

        r"""
        Load and evaluate the Planck 2018 lensed temperature spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Lensed CMB temperature spectrum.
        """
        F   = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/Planck18_Theory.txt'))
        F[:, 1] /= F[:, 0] * (F[:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F   = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = Uniform()


class kSZG15(Component):


    r"""
    George et al. kinetic-SZ foreground template.
    
    The frequency response is uniform in thermodynamic CMB units.
    """
    def Cl_func(ell): 

        r"""
        Load and evaluate the kinetic-SZ template.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Kinetic-SZ angular power spectrum.
        """
        F = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/G15_kSZ_Theory.txt'))
        F[1:, 1] /= F[1:, 0] * (F[1:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = Uniform()


class tSZG15(Component):


    r"""
    George et al. thermal-SZ foreground template.
    
    The nonrelativistic tSZ SED is normalized at 154.1 GHz.
    """
    def Cl_func(ell): 

        r"""
        Load and evaluate the thermal-SZ template.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Thermal-SZ angular power spectrum.
        """
        F = np.loadtxt(os.path.join(os.path.dirname(__file__), '../theorymodels/G15_tSZ_Theory.txt'))
        F[1:, 1] /= F[1:, 0] * (F[1:, 0] + 1) / (2*np.pi) #Convert from D_ell to C_ell
        F[:,1]   *= 4.38**2
        F = interpolate.interp1d(F[:, 0], F[:, 1], kind = 'linear', bounds_error = False, fill_value = 'extrapolate') 
        return np.where((ell > 1), F(ell), 0)
    
    Cls = Cls(function = Cl_func)
    SED = tSZ() 
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency
    

class InfraredPoissonG15(Component):

    r"""
    Poisson infrared foreground template normalized at 154.1 GHz.
    """
    Cls = Cls(function = lambda ell : 9.16 * (ell/3000)**2 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = ModifiedBlackBody(beta = 1.505, T = 20)
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency

class InfraredClusteredG15(Component):

    r"""
    Clustered infrared foreground template normalized at 154.1 GHz.
    """
    Cls = Cls(function = lambda ell :  3.46 * (ell/3000)**0.8 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = ModifiedBlackBody(beta = 2.510, T = 20)
    SED = SED / SED.eval(154.1 * 1e9) #Normalize to G15 frequency

class RadioG15(Component):

    r"""
    Poisson radio foreground template normalized at 150.5 GHz.
    """
    Cls = Cls(function = lambda ell : 1.06 * (ell/3000)**2 / ( ell * (ell + 1) / (2 * np.pi) ))
    SED = PowerLaw(alpha = -0.6)
    SED = SED / SED.eval(150.5 * 1e9) #Normalize to G15 frequency