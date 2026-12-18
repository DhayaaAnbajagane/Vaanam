"""
Instrumental and atmospheric noise models for CMB experiments.

:class:`NoiseCls` is a white-plus-atmospheric noise spectrum, and :class:`NoiseComponent`
holds one per observing band. Subclasses such as :class:`NoisePlanck`, :class:`NoiseSPT3G`
and :class:`NoiseSO` give the temperature-noise parameters of specific experiments.
"""

import numpy as np, copy

__all__ = ['NoiseCls', 'NoiseComponent', 'NoiseSPT3G', 'NoiseACTDR6', 
           'NoiseSO', 'NoiseASO', 'NoisePlanck', 'NoiseS4Wide']

class NoiseCls:

    r"""
    Represent a white-plus-atmospheric angular noise spectrum.
    This has NOT been deconvolved by the instrument beam.
    
    Parameters
    ----------
    N_white : float
        White-noise map depth in :math:`\mu\mathrm{K}\,\mathrm{arcmin}`.
    N_atm : float
        Atmospheric-noise amplitude in
        :math:`\mu\mathrm{K}\,\mathrm{arcmin}`.
    ell_knee : float
        Multipole at which the atmospheric contribution reaches its
        reference amplitude.
    alpha_knee : float
        Power-law index of the low-multipole atmospheric component.
    """

    def __init__(self, N_white, N_atm, ell_knee, alpha_knee):

        r"""
        Initialize the analytic noise-spectrum model.
        
        Parameters
        ----------
        N_white : float
            White-noise map depth in
            :math:`\mu\mathrm{K}\,\mathrm{arcmin}`.
        N_atm : float
            Atmospheric-noise amplitude in
            :math:`\mu\mathrm{K}\,\mathrm{arcmin}`.
        ell_knee : float
            Atmospheric knee multipole.
        alpha_knee : float
            Atmospheric power-law index.
        """

        self.N_white    = N_white
        self.N_atm      = N_atm
        self.ell_knee   = ell_knee
        self.alpha_knee = alpha_knee

    def eval(self, ell):

        r"""
        Evaluate the angular noise power spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the spectrum.
        
        Returns
        -------
        N_ell : numpy.ndarray
            Noise power spectrum in :math:`\mu\mathrm{K}^2\,\mathrm{sr}`.
        """
        return np.radians(1/60)**2 * (self.N_white**2 + self.N_atm**2 * np.power(ell/self.ell_knee, -self.alpha_knee))

class NoiseComponent:
    """
    Separate class for NoiseComponent, since here
    the Cls do change per band, whereas for astrophysical
    components, we keep same Cls but vary only frequence responses.
    """
    name,  bands = None, None
    lknee, aknee = None, None
    Ninst, Natm  = None, None
    
    def __init__(self):

        r"""
        Initialize band-indexed instrumental and atmospheric noise data.
        
        The class-level arrays ``Ninst``, ``Natm``, ``aknee``, and
        ``lknee`` are converted to dictionaries keyed by observing
        frequency.
        
        Raises
        ------
        TypeError
            If the class-level band and noise arrays cannot be paired.
        """

        self.Ninst = {k:v for k, v in zip(self.bands, self.Ninst)}
        self.Natm  = {k:v for k, v in zip(self.bands, self.Natm)}
        self.aknee = {k:v for k, v in zip(self.bands, self.aknee)}
        self.lknee = {k:v for k, v in zip(self.bands, self.lknee)}

    def power(self, ell, nu, nu2 = None):

        r"""
        Evaluate the auto- or cross-band noise power spectrum.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the noise.
        nu : float
            First observing frequency in Hz.
        nu2 : float, optional
            Second observing frequency in Hz. Defaults to ``nu``.
        
        Returns
        -------
        N_ell : numpy.ndarray
            Noise spectrum in :math:`\mu\mathrm{K}^2\,\mathrm{sr}`.
            Cross-band noise is set to zero.
        
        Notes
        -----
        The requested frequency is associated with the nearest available
        instrumental band.
        """
        
        ell = np.atleast_1d(ell)

        if nu2 is None: nu2 = nu
        
        if nu2 != nu:
            return np.zeros(ell.size) #Noise uncorrelated between bands
        else:
            nu_label = self.bands[np.argmin(np.abs(nu - self.bands))]

            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                N_ell  = self.Ninst[nu_label]**2 + self.Natm[nu_label]**2 * np.power(ell/self.lknee[nu_label], -self.aknee[nu_label])
                N_ell *= np.radians(1/60)**2
                N_ell  = np.where(ell == 0, 0, N_ell)
        
        return N_ell
    

    def powermatrix(self, ell, nu):

        r"""
        Construct the frequency-frequency noise covariance matrix.
        
        Parameters
        ----------
        ell : array_like
            Multipoles at which to evaluate the covariance.
        nu : array_like
            Observing frequencies in Hz.
        
        Returns
        -------
        N_ell : numpy.ndarray
            Diagonal covariance array with shape
            ``(n_frequency, n_frequency, n_ell)``.
        """

        nu  = np.atleast_1d(nu)
        ell = np.atleast_1d(ell)

        N_ell = np.zeros([nu.size, nu.size, ell.size])
        for n_i in range(nu.size):
            N_ell[n_i, n_i] = self.power(ell, nu[n_i], nu[n_i])        

        return N_ell
    

    def __add__(self, other):

        r"""
        Combine the frequency bands of two noise components.
        
        Parameters
        ----------
        other : NoiseComponent
            Noise component whose bands are appended to this component.
        
        Returns
        -------
        combined : NoiseComponent
            Deep copy containing the union of both band dictionaries.
        
        Raises
        ------
        AssertionError
            If ``other`` is not a :class:`NoiseComponent`.
        """

        assert isinstance(other, NoiseComponent), f"Can only add NoiseComponent with itself. You added a {type(other)} object"

        #We convert arrays to dicts in __init__ so we can do this here
        self.Ninst = self.Ninst | other.Ninst
        self.Natm  = self.Natm  | other.Natm
        self.aknee = self.aknee | other.aknee
        self.lknee = self.lknee | other.lknee
        self.bands = np.array([k for k in self.Ninst.keys()])
        self.name  = "%s + %s" % (self.name, other.name)

        return copy.deepcopy(self)


    
class NoiseSPT3G(NoiseComponent):

    r"""
    SPT-3G instrumental and atmospheric temperature-noise model.
    
    The model defines noise parameters for the 90, 150, and 220 GHz
    observing bands.
    """

    #Using https://arxiv.org/pdf/2112.07656

    bands = np.array([90,  150, 220]) * 1e9
    Ninst = np.array([3.0, 2.2, 8.8]); Natm = Ninst * 1
    aknee = np.array([3.0, 4.0, 4.0])
    lknee = np.array([1200, 2200, 2300])


class NoiseACTDR6(NoiseComponent):

    r"""
    ACT DR6 instrumental and atmospheric temperature-noise model.
    
    The model defines approximate noise parameters for the 90, 150,
    and 220 GHz observing bands.
    """

    #Using https://arxiv.org/pdf/2307.01258 for Ninst (Table 1)
    #Using https://arxiv.org/pdf/2007.07290 for 1/f noise (Sec 6)

    bands = np.array([90,   150,  220]) * 1e9
    Ninst = np.array([20.0, 20.0, 65.0]); Natm = Ninst * 1
    aknee = np.array([3.0,  3.0,  3.0])
    lknee = np.array([2000, 3000, 4000])


class NoiseSO(NoiseComponent): 

    r"""
    Simons Observatory wide-survey temperature-noise model.
    
    The model includes six observing bands and a low-multipole
    atmospheric contribution.
    """

    bands = np.array([30, 40, 90, 150, 220, 270]) * 1e9
    Ninst = np.array([71.0, 36.0, 8.0, 10.0, 22.0, 54.0])
    Natm  = np.array([100, 39, 230, 1500, 17e3, 31e3]) * (4*np.pi*0.4)/(5*365.25*24*3600 * 0.2 * 0.85) #from https://arxiv.org/pdf/1808.07445
    Natm  = Natm / np.radians(1/60)**2 #Convert from radians back to arcmin. Needed internally in pipeline
    Natm  = np.sqrt(Natm) #in muK.arcmin
    aknee = np.ones_like(Natm) * 3.5
    lknee = np.ones_like(Natm) * 1000


class NoiseASO(NoiseComponent): 

    r"""
    Advanced Simons Observatory temperature-noise model.
    
    The atmospheric amplitudes account for the assumed observing time
    and increased detector count in the second survey phase.
    """

    bands = np.array([27, 39, 93, 145, 225, 280]) * 1e9
    Ninst = np.array([39.0, 20.0, 3.5, 3.8, 9.1, 22.0])

    #Following https://arxiv.org/abs/2503.00636 (Appendix A)
    #Alongside values from https://arxiv.org/pdf/1808.07445
    #like used for SO.
    T1    = (3*365.25*24*3600 * 0.2 * 0.85)
    T2    = (6*365.25*24*3600 * 0.2 * 0.85) * np.array([1, 1, 2, 2, 2, 2]) #Account for increased detector count in 2nd phase
    Natm  = np.array([100, 39, 230, 1500, 17e3, 31e3]) * (4*np.pi*0.4)/(T1 + T2)
    Natm  = Natm / np.radians(1/60)**2 #Convert from radians back to arcmin. Needed internally in pipeline
    Natm  = np.sqrt(Natm) #in muK.arcmin
    aknee = np.ones_like(Natm) * 3.5
    lknee = np.ones_like(Natm) * 1000


class NoisePlanck(NoiseComponent):

    r"""
    Planck temperature-noise model.
    
    Instrumental noise is supplied for five frequency bands. The
    atmospheric contribution is identically zero.
    """
    
    bands = np.array([100,  143,  217,  353,   545]) * 1e9 
    Ninst = np.array([77.4, 33.0, 46.8, 153.6, 818.2]) #Table 1 in https://arxiv.org/pdf/1911.05717
    
    #No atmosphere in Planck. There is still a 1/f noise but we're ignoring it here.
    Natm  = np.zeros_like(Ninst)
    aknee = np.ones_like(Natm) * 0
    lknee = np.ones_like(Natm) * -99


class NoiseS4Wide(NoiseComponent): 

    r"""
    CMB-S4 wide-survey temperature-noise model.
    
    The model supplies white and low-multipole noise parameters for
    six observing bands.
    """

    bands = np.array([30, 40, 90, 150, 220, 270]) * 1e9
    Ninst = np.array([21.8, 12.4, 2.0, 2.0, 6.9, 16.7]); Natm = Ninst
    aknee = np.ones_like(Natm) * 3.5
    lknee = np.array([471, 478, 2154, 4364, 7334, 7308])