"""
Spectral energy distributions (SEDs) of millimeter-wave sky components.

Includes blackbody (:class:`BlackBody`, :class:`dBdT`), power-law, modified-blackbody and
nonrelativistic thermal-SZ responses, and :func:`convert_B_to_deltaT` for converting
specific intensity to CMB temperature units.
"""

import numpy as np
from scipy import interpolate
from .constants import c, h, k, Tcmb

__all__ = ['BaseSED', 'Uniform', 'BlackBody', 'convert_B_to_deltaT', 
           'dBdT', 'PowerLaw', 'ModifiedBlackBody', 'tSZ']

class BaseSED:

    r"""
    Represent a spectral energy distribution.
    
    Parameters
    ----------
    function : callable, optional
        Function mapping frequency in Hz to spectral response.
    nu : array_like, optional
        Frequencies used to tabulate an interpolated SED.
    B : array_like, optional
        Tabulated response values corresponding to ``nu``.
    """
    def __init__(self, function = None, nu = None, B = None):

        r"""
        Initialize a functional or tabulated spectral response.
        
        Parameters
        ----------
        function : callable, optional
            Direct frequency-response function.
        nu : array_like, optional
            Frequencies of a tabulated response.
        B : array_like, optional
            Response values. When both ``nu`` and ``B`` are supplied, a
            shape-preserving interpolator is constructed.
        """
        
        self.function = function
        self.nu = nu
        self.B  = B

        if (nu is not None) & (B is not None):
            self.function = interpolate.PchipInterpolator(nu, B, extrapolate = False)


    def eval(self, nu):

        r"""
        Evaluate the spectral response.
        
        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        response : numpy.ndarray
            Spectral response evaluated at ``nu``.
        """
        return self.function(nu)
    
    def __mul__(self, other):

        r"""
        Multiply this SED by another SED or a scalar.
        
        Parameters
        ----------
        other : SED or scalar
            Multiplicative response.
        
        Returns
        -------
        New : SED
            New SED evaluating the product.
        """
        
        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})

        if isinstance(other, BaseSED):
            New.eval = lambda nu : self.eval(nu) * other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) * other
        
        return New
    
    def __div__(self, other):

        r"""
        Divide this SED by another SED or a scalar.
        
        Parameters
        ----------
        other : SED or scalar
            Divisor.
        
        Returns
        -------
        New : SED
            New SED evaluating the ratio.
        """

        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})
        
        if isinstance(other, BaseSED):
            New.eval = lambda nu : self.eval(nu) / other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) / other
        
        return New
    
    __rmul__ = __mul__
    __rdiv__ = __truediv__ = __rtruediv__ = __div__

    def __sub__(self, other):

        r"""
        Subtract another SED or scalar response.
        
        Parameters
        ----------
        other : SED or scalar
            Response to subtract.
        
        Returns
        -------
        New : SED
            New SED evaluating the difference.
        """

        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})
        
        if isinstance(other, BaseSED):
            New.eval = lambda nu : self.eval(nu) - other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) - other
        
        return New
    

class Uniform(BaseSED):

    r"""
    Frequency-independent unit spectral response.
    """
    def eval(self, nu): 
        r"""
        Return a unit response at every frequency.

        Parameters
        ----------
        nu : array_like
            Frequencies defining the output shape.

        Returns
        -------
        response : numpy.ndarray
            Array of ones.
        """

        return np.ones_like(nu)

    
class BlackBody(BaseSED):

    r"""
    Planck blackbody spectral energy distribution.
    
    Parameters
    ----------
    T : float
        Blackbody temperature in kelvin.
    """
    def __init__(self, T, **kwargs):

        r"""
        Initialize a blackbody SED.
        
        Parameters
        ----------
        T : float
            Blackbody temperature in kelvin.
        **kwargs
            Additional arguments passed to :class:`SED`.
        """
        self.T = T
        super().__init__(**kwargs)

    def eval(self, nu):

        r"""
        Evaluate the Planck specific intensity.
        
        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        B_nu : numpy.ndarray
            Blackbody spectral radiance in SI units.
        """
        term1 = 2*h*nu**3/c**2
        term2 = 1/(np.exp(h*nu/k/self.T) - 1)
        return term1 * term2

    def derivative_T(self, nu):

        r"""
        Evaluate the temperature derivative of the Planck spectrum.
        
        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        dB_dT : numpy.ndarray
            Derivative of spectral radiance with respect to temperature.
        """
        term1 = 2*h**2*nu**4/c**2/k
        term2 = np.exp(h*nu/k/self.T)/(np.exp(h*nu/k/self.T) - 1)**2
        term3 = 1/self.T**2
         
        return term1 * term2 * term3


def convert_B_to_deltaT(nu): 
    r"""
    Convert specific-intensity units to CMB temperature units.

    Parameters
    ----------
    nu : array_like
        Frequencies in Hz.

    Returns
    -------
    conversion : numpy.ndarray
        Multiplicative conversion from intensity to
        :math:`\mu\mathrm{K}_{\mathrm{CMB}}`.
    """

    return 1/BlackBody(Tcmb).derivative_T(nu) * 1e6 #Kelvin to microkelvin.


class dBdT(BlackBody):

    r"""
    Spectral response equal to the temperature derivative of a blackbody.
    """
    def eval(self, nu): 
        r"""
        Evaluate the blackbody temperature derivative.

        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.

        Returns
        -------
        response : numpy.ndarray
            :math:`\partial B_\nu/\partial T`.
        """
        return self.derivative_T(nu)


    
class PowerLaw(BaseSED):

    r"""
    Power-law SED expressed in CMB temperature units.
    
    Parameters
    ----------
    alpha : float
        Frequency power-law index.
    """
    def __init__(self, alpha, **kwargs):

        r"""
        Initialize a power-law SED.
        
        Parameters
        ----------
        alpha : float
            Frequency power-law index.
        **kwargs
            Additional arguments passed to :class:`SED`.
        """
        self.alpha = alpha
        super().__init__(**kwargs)

    def eval(self, nu):

        r"""
        Evaluate the power-law response.
        
        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        response : numpy.ndarray
            Power-law response converted to CMB temperature units.
        """
        return nu**self.alpha * convert_B_to_deltaT(nu)


class ModifiedBlackBody(BlackBody):

    r"""
    Modified-blackbody SED expressed in CMB temperature units.
    
    Parameters
    ----------
    T : float
        Dust temperature in kelvin.
    beta : float
        Emissivity power-law index.
    """
    
    def __init__(self, T, beta, **kwargs):

        r"""
        Initialize a modified-blackbody SED.
        
        Parameters
        ----------
        T : float
            Blackbody temperature in kelvin.
        beta : float
            Emissivity index.
        **kwargs
            Additional arguments passed to :class:`BlackBody`.
        """
        self.beta = beta
        super().__init__(T, **kwargs)   

    def eval(self, nu): 
        r"""
        Evaluate the modified-blackbody response.

        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.

        Returns
        -------
        response : numpy.ndarray
            Modified-blackbody response in CMB temperature units.
        """

        return nu**self.beta * super().eval(nu) * convert_B_to_deltaT(nu)
    
    def derivative_T(self, nu): 
        r"""
        Evaluate the stored modified-blackbody temperature response.

        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.

        Returns
        -------
        response : numpy.ndarray
            Frequency-dependent response used by this model.
        """  
        return nu**self.beta * convert_B_to_deltaT(nu)


class tSZ(BaseSED):

    r"""
    Nonrelativistic thermal Sunyaev-Zel'dovich spectral response.
    """

    def eval(self, nu): 

        r"""
        Evaluate the nonrelativistic thermal-SZ frequency function.
        
        Parameters
        ----------
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        g_nu : numpy.ndarray
            Dimensionless thermal-SZ response
            :math:`x\coth(x/2)-4`.
        """
        x = h*nu/k/Tcmb
        g = x/np.tanh(x/2) - 4
        return g