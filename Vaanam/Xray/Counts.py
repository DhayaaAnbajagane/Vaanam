"""
Galactic absorption of X-ray maps.

:class:`ApplyHIAbsorption` attenuates maps by photoelectric absorption, given a map
of the Galactic hydrogen column density.
"""

import numpy as np
from tqdm import tqdm
from ..utils import BaseMemmapParallel
from scipy.integrate import trapezoid

__all__ = ['ApplyHIAbsorption']

class ApplyHIAbsorption(BaseMemmapParallel):
    r"""
    Attenuate X-ray maps by photoelectric absorption in the Galactic interstellar medium.

    For each pixel, the transmitted fraction
    :math:`\exp[-N_{\rm H}\, \sigma(E)]` is averaged over the energy range of the
    bandpass, using the cross-section of :meth:`HI_absorption_sigma`. The average is
    uniform in energy over the grid ``Bandpass.E``; the bandpass weights are not
    used. The resulting map of transmission factors is computed once, when the
    class is created.

    Parameters
    ----------
    Bandpass : object
        Bandpass providing an energy grid ``Bandpass.E`` in keV, such as an
        :class:`~Vaanam.Xray.Bandpass.EnergyBandPass`.
    HImap : numpy.ndarray
        HEALPix map of the Galactic hydrogen column density :math:`N_{\rm H}`, in
        cm^-2.
    verbose : bool, optional
        If True, show a progress bar while computing the transmission map.

    Attributes
    ----------
    attenuate : numpy.ndarray
        Band-averaged transmission factor in each pixel, between 0 and 1.
    """

    def __init__(self, Bandpass, HImap, verbose = False):

        self.attenuate  = self._setup(Bandpass, HImap, verbose)

    def _setup(self, bandpass, HImap, verbose):

        E   = bandpass.E
        sig = self.HI_absorption_sigma(E)
        dE  = np.diff(E)

        assert np.all(sig >= 0), "Somehow we have negative values of the cross-section. Check self.HI_absorption_sigma routine"

        tau = 0
        itr = range(dE.size)

        if verbose: itr = tqdm(itr, desc = 'Calculating HI absorption map')

        #Doing trapezoid integration
        for i in itr: 
            tau += dE[i] * (np.exp(-HImap * sig[i]) + np.exp(-HImap * sig[i+1]))/2

        assert np.isclose(trapezoid(np.exp(-HImap[0] * sig), E), tau[0]), "Our trapezoid integral does not match scipy's trapezoid"

        #Apply normalization
        tau = tau / np.sum(dE)

        assert np.all(tau <= 1), "We have a tau > 1. HI absorportion cannot lead to tau > 1. Check the input map."
        assert np.all(tau >= 0), "We have a tau < 0. HI absorportion cannot lead to negative factors. Check the input map."

        return tau


    def process(self, maps):
        """
        Multiply maps by the absorption transmission factors.

        Parameters
        ----------
        maps : numpy.ndarray
            Maps with shape ``(n_maps, n_pixels)``, at the same resolution as
            ``HImap``.

        Returns
        -------
        absorbed : numpy.ndarray
            The absorbed maps, with the same shape as ``maps``.
        """

        assert maps.shape[1] == self.attenuate.shape[0], "Map sizes mismatcing"

        return maps * self.attenuate[None, :]
    

    def HI_absorption_sigma(self, E_kev):
        """
        Photoelectric absorption cross-section per hydrogen atom.

        Uses the piecewise-polynomial fit of the ``wabs`` absorption model
        (Morrison & McCammon 1983), which covers 0.03 to 10 keV. Above 10 keV
        the last segment of the fit is extrapolated.

        Parameters
        ----------
        E_kev : float or array_like
            Photon energies in keV.

        Returns
        -------
        sigma : float or numpy.ndarray
            Cross-section in cm^2. A scalar is returned for a single energy.
        """
        out = np.array([self._wabs(e) for e in np.atleast_1d(E_kev)])
        if out.size == 1: out = out[0]
        return out

    def _wabs(self, E):
        """
        Galactic absorption model (wabs).

        Parameters
        ----------
        E : float
            Energy in keV.

        Returns
        -------
        sigma : float
            Absorption cross-section.
        """

        emarray = np.array([
            0.1, 0.284, 0.4, 0.532, 0.707, 0.867, 1.303, 1.840,
            2.471, 3.210, 4.038, 7.111, 8.331, 10.0
        ])

        c0 = np.array([
            17.3, 34.6, 78.1, 71.4, 95.5, 308.9, 120.6, 141.3,
            202.7, 342.7, 352.2, 433.9, 629.0, 701.2
        ])

        c1 = np.array([
            608.1, 267.9, 18.8, 66.8, 145.8, -380.6, 169.3,
            146.8, 104.7, 18.7, 18.7, -2.4, 30.9, 25.2
        ])

        c2 = np.array([
            -2150., -476.1, 4.3, -51.4, -61.1, 294.0, -47.7,
            -31.5, -17.0, 0.0, 0.0, 0.75, 0.0, 0.0
        ])

        # Loop over bins
        for i in range(14):
            if E < emarray[i]:
                sigma = (c0[i] + c1[i]*E + c2[i]*E**2) / E**3 * 1e-24
                return sigma

        # If E >= all bins, use last index (i = 13)
        i = 13
        sigma = (c0[i] + c1[i]*E + c2[i]*E**2) / E**3 * 1e-24
        return sigma