"""
Gaussian instrument beams, and wrappers that apply or remove them.

:class:`Beam` and :class:`UnitBeam` act at a single frequency, while subclasses of
:class:`ChromaticGaussianBeam` (e.g. :class:`BeamPlanck`, :class:`BeamSPT`, :class:`BeamSO`)
give the beam in each band of an experiment. :class:`ConvolvedCls`, :class:`DeconvolvedCls`,
:class:`ConvolvedComponent` and :class:`DeconvolvedComponent` apply or remove a beam from
angular spectra and multifrequency components.
"""

import numpy as np, copy
from .Noise import NoiseComponent


__all__ = ['Beam', 'UnitBeam', 'ConvolvedCls', 'DeconvolvedCls', 'ChromaticGaussianBeam',
           'BeamPlanck', 'BeamSPT', 'BeamACT', 'BeamSO', 'BeamASO', 'BeamS4Wide',
           'ConvolvedComponent', 'DeconvolvedComponent']


class Beam:

    r"""
    Represent a Gaussian harmonic-space beam.
    
    Parameters
    ----------
    scale : float
        Gaussian width parameter supplied in the convention expected
        by this implementation.
    mode : str, optional
        Beam model label. Currently stored for bookkeeping.
    """
    def __init__(self, scale, mode = 'gaussian'):

        r"""
        Initialize the Gaussian beam model.
        
        Parameters
        ----------
        scale : float
            Input beam scale.
        mode : str, optional
            Beam model label.
        """

        self.mode  = mode
        self.scale = scale * np.sqrt(8 * np.log(2)) 

    def eval(self, ell):

        r"""
        Evaluate the beam transfer function.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the beam.
        
        Returns
        -------
        B_ell : numpy.ndarray
            Harmonic-space beam response.
        """
        return np.exp( -self.scale * ell*(ell + 1)/2)
    

class UnitBeam:

    r"""
    Beam model with unit response at every multipole.
    Useful for maintaining consistent API with :class:`Beam`
    but not applying any smoothing
    """
    def __init__(self, scale, mode = 'gaussian'):

        r"""
        Initialize a unit-response beam.
        
        Parameters
        ----------
        scale : float
            Stored beam scale.
        mode : str, optional
            Stored beam model label.
        """

        self.mode  = mode
        self.scale = scale * np.sqrt(8 * np.log(2)) 

    def eval(self, ell):

        r"""
        Return a unit beam response.
        
        Parameters
        ----------
        ell : array_like
            Multipoles defining the output shape.
        
        Returns
        -------
        B_ell : numpy.ndarray
            Array of ones with the same shape as ``ell``.
        """
        return np.ones_like(ell)

    
        
class ConvolvedCls:

    r"""
    Wrap an angular spectrum with beam convolution.
    
    Parameters
    ----------
    Cls : object
        Spectrum object exposing ``eval(ell)``.
    Beam : object
        Beam object exposing ``eval(ell)``.
    """

    def __init__(self, Cls, Beam):

        r"""
        Initialize the convolved-spectrum wrapper.
        
        Parameters
        ----------
        Cls : object
            Underlying angular power spectrum.
        Beam : object
            Harmonic beam transfer function.
        """
        self.Cls  = Cls
        self.Beam = Beam

    def eval(self, ell):

        r"""
        Evaluate the beam-convolved angular spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Spectrum multiplied by :math:`B_\ell^2`.
        """
        return self.Cls.eval(ell) * self.Beam.eval(ell)**2
    

class DeconvolvedCls:

    r"""
    Wrap an angular spectrum with beam deconvolution.
    
    Parameters
    ----------
    Cls : object
        Spectrum object exposing ``eval(ell)``.
    Beam : object
        Beam object exposing ``eval(ell)``.
    """

    def __init__(self, Cls, Beam):

        r"""
        Initialize the deconvolved-spectrum wrapper.
        
        Parameters
        ----------
        Cls : object
            Underlying angular power spectrum.
        Beam : object
            Harmonic beam transfer function.
        """
        self.Cls  = Cls
        self.Beam = Beam

    def eval(self, ell):

        r"""
        Evaluate the beam-deconvolved angular spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        Cell : numpy.ndarray
            Spectrum divided by :math:`B_\ell^2`.
        """
        return self.Cls.eval(ell) / self.Beam.eval(ell)**2
    

class ChromaticGaussianBeam:

    r"""
    Base class for frequency-dependent Gaussian instrument beams.
    
    Subclasses define observing ``bands`` in Hz and corresponding beam
    FWHM values ``scale`` in arcminutes.
    """
    bands = None
    scale = None #in arcmin
    
    def __init__(self):

        r"""
        Build the frequency-to-beam-width lookup table.
        
        Raises
        ------
        AssertionError
            If a subclass does not define ``bands`` and ``scale``.
        """

        assert self.bands is not None, "You are using base class. You need to define a class with known bands"
        assert self.scale is not None, "You are using base class. You need to define a class with known scale"

        self.scale_dict = {n:s for n, s in zip(self.bands, self.scale)}


    def get_scale(self, nu):

        r"""
        Return the Gaussian beam width nearest to a frequency.
        
        Parameters
        ----------
        nu : float
            Observing frequency in Hz.
        
        Returns
        -------
        scale : float
            Gaussian width :math:`\sigma` in radians.
        """

        nu_label = self.bands[np.argmin(np.abs(nu - self.bands))]
        scale    = self.scale_dict[nu_label] * 1/60 * np.pi/180 / np.sqrt(8 * np.log(2)) 

        return scale


    def power(self, ell, nu, nu2 = None):

        r"""
        Evaluate the two-frequency beam power response.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the response.
        nu : float
            First observing frequency in Hz.
        nu2 : float, optional
            Second observing frequency in Hz. Defaults to ``nu``.
        
        Returns
        -------
        B_ell : numpy.ndarray
            Product of the two Gaussian beam responses.
        """

        nu2 = nu2 if nu2 is not None else nu
        s1  = self.get_scale(nu)
        s2  = self.get_scale(nu2)
        
        B_ell = np.exp( -(s1**2 + s2**2) * ell*(ell + 1)/2)

        return B_ell
    

    def powermatrix(self, ell, nu):

        r"""
        Construct the full frequency-frequency beam matrix.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the response.
        nu : array_like
            Observing frequencies in Hz.
        
        Returns
        -------
        B_ell : numpy.ndarray
            Beam matrix with shape
            ``(n_frequency, n_frequency, n_ell)``.
        """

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

        r"""
        Combine the bands of two chromatic beam models.
        
        Parameters
        ----------
        other : ChromaticGaussianBeam
            Beam model whose bands are appended.
        
        Returns
        -------
        combined : ChromaticGaussianBeam
            Deep copy containing both band sets.
        """

        assert isinstance(other, ChromaticGaussianBeam), f"Can only add ChromaticGaussianBeam with itself. You added a {type(other)} object"

        self.bands      = np.concatenate([self.bands, other.bands])
        self.scale      = np.concatenate([self.scale, other.scale])
        self.scale_dict = self.scale_dict | other.scale_dict

        return copy.deepcopy(self)
    
    __radd__ = __add__


class BeamPlanck(ChromaticGaussianBeam):

    r"""
    Planck Gaussian beam model for five frequency bands.
    """
    bands = np.array([100,  143,  217,  353,  545]) * 1e9 
    scale = np.array([9.69, 7.30, 5.02, 4.94, 4.83]) #in arcmin
    
class BeamSPT(ChromaticGaussianBeam):

    r"""
    SPT Gaussian beam model for the 90, 150, and 220 GHz bands.
    """
    bands = np.array([90,  150, 220]) * 1e9
    scale = np.array([1.7, 1.2, 1.0]) #in arcmin

class BeamACT(ChromaticGaussianBeam):

    r"""
    ACT Gaussian beam model for the 90, 150, and 220 GHz bands.
    """
    bands = np.array([90,  150, 220]) * 1e9
    scale = np.array([2.1, 1.4, 1.0]) #in arcmin

class BeamSO(ChromaticGaussianBeam):

    r"""
    Simons Observatory Gaussian beam model for six frequency bands.
    """
    bands = np.array([30,  40,  90,  150, 220, 270]) * 1e9
    scale = np.array([7.4, 5.1, 2.2, 1.4, 1.0, 0.9]) #in arcmin

class BeamASO(ChromaticGaussianBeam):

    r"""
    Advanced Simons Observatory Gaussian beam model for six bands.
    """
    bands = np.array([27,  39,  93,  145, 225, 280]) * 1e9
    scale = np.array([7.4, 5.1, 2.2, 1.4, 1.0, 0.9]) #in arcmin

class BeamS4Wide(ChromaticGaussianBeam):

    r"""
    CMB-S4 wide-survey Gaussian beam model for six bands.
    """
    bands = np.array([30,  40,  90,  150, 220, 270]) * 1e9
    scale = np.array([7.3, 5.5, 2.3, 1.5, 1.0, 0.8]) #in arcmin


class ConvolvedComponent:

    r"""
    Couple an astrophysical or noise component to a chromatic beam.
    
    Parameters
    ----------
    Component : object
        Component exposing ``power`` and ``powermatrix`` methods.
    ChromaticBeam : object
        Frequency-dependent beam model.
    """

    def __init__(self, Component, ChromaticBeam):

        r"""
        Initialize the beam-convolved component wrapper.
        
        Parameters
        ----------
        Component : object
            Astrophysical or instrumental component.
        ChromaticBeam : object
            Frequency-dependent beam model.
        """
        self.Component     = Component
        self.ChromaticBeam = ChromaticBeam

    def power(self, ell, nu, nu2 = None):

        r"""
        Evaluate the beam-convolved component spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles.
        nu : float
            First frequency in Hz.
        nu2 : float, optional
            Second frequency in Hz.
        
        Returns
        -------
        Cell : numpy.ndarray
            Beam-convolved component spectrum.
        """

        if isinstance(self.Component, NoiseComponent):
            return self.Component.power(ell, nu, nu2) #Noise already has beam in it
        else:
            return self.ChromaticBeam.power(ell, nu, nu2) * self.Component.power(ell, nu, nu2)
        
    def powermatrix(self, ell, nu):

        r"""
        Evaluate the beam-convolved multifrequency covariance.
        
        Parameters
        ----------
        ell : array_like
            Multipoles.
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        Cell : numpy.ndarray
            Frequency-frequency covariance matrix.
        """

        if isinstance(self.Component, NoiseComponent):
            return self.Component.powermatrix(ell, nu, nu) #Noise already has beam in it
        else:
            return self.ChromaticBeam.powermatrix(ell, nu, nu) * self.Component.powermatrix(ell, nu, nu)
        


class DeconvolvedComponent(ConvolvedComponent):

    r"""
    Component wrapper that removes instrumental beam suppression.
    
    Noise components are divided by the chromatic beam response;
    astrophysical components are returned unchanged.
    """
    
    def power(self, ell, nu, nu2 = None):

        r"""
        Evaluate a beam-deconvolved component spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles.
        nu : float
            First frequency in Hz.
        nu2 : float, optional
            Second frequency in Hz.
        
        Returns
        -------
        Cell : numpy.ndarray
            Deconvolved component spectrum.
        """

        if isinstance(self.Component, NoiseComponent):
            return 1/self.ChromaticBeam.power(ell, nu, nu2) * self.Component.power(ell, nu, nu2) #Noise already has beam in it
        else:
            return self.Component.power(ell, nu, nu2)
        
    
    def powermatrix(self, ell, nu):

        r"""
        Evaluate the beam-deconvolved multifrequency covariance.
        
        Parameters
        ----------
        ell : array_like
            Multipoles.
        nu : array_like
            Frequencies in Hz.
        
        Returns
        -------
        Cell : numpy.ndarray
            Deconvolved frequency-frequency covariance.
        """

        if isinstance(self.Component, NoiseComponent):
            return 1/self.ChromaticBeam.powermatrix(ell, nu) * self.Component.powermatrix(ell, nu) #Noise already has beam in it
        else:
            return self.Component.powermatrix(ell, nu)