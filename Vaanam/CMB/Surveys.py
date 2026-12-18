"""
Thermal-SZ ILC map makers and Gaussian sky simulators for specific CMB surveys.

Each class (e.g. :class:`PlancktSZMaker`, :class:`SPT3GtSZMaker`, :class:`SOPlancktSZMaker`)
combines the beams and noise of one or more experiments with a common set of CMB and
foreground components. It computes thermal-SZ ILC weights and, through :class:`BaseSimMap`,
draws correlated multifrequency Gaussian maps.
"""

import numpy as np
import healpy as hp

from .Noise import NoisePlanck, NoiseSPT3G, NoiseACTDR6, NoiseSO, NoiseASO, NoiseS4Wide
from .Foregrounds.Analytic import (CMBLensedTemperatureP18, kSZG15, RadioG15, 
                                   InfraredClusteredG15, InfraredPoissonG15)
from .Beam import BeamSPT, BeamSO, BeamASO, BeamPlanck, BeamS4Wide, BeamACT
from .ILC import MVtSZMaker, BaseILC
from ..utils import sht

BASE_FOREGROUND = [CMBLensedTemperatureP18(), InfraredClusteredG15(), 
                   InfraredPoissonG15(), RadioG15(), kSZG15()]



__all__ = ['BaseSimMap', 'SurveyMVtSZMaker', 'PlancktSZMaker', 'SPT3GtSZMaker', 
           'ACTDR6tSZMaker', 'SOtSZMaker', 'ASOtSZMaker', 'S4WidetSZMaker', 
           'SPT3GPlancktSZMaker', 'ACTDR6PlancktSZMaker', 'SOPlancktSZMaker', 
           'ASOPlancktSZMaker', 'SPT3GASOPlancktSZMaker',]

class BaseSimMap(BaseILC):

    r"""
    Mixin for generating correlated multifrequency Gaussian sky maps.
    
    The total component covariance is converted into correlated
    spherical-harmonic coefficients and then synthesized into HEALPix
    maps.
    """

    def _matrix_sqrt(self, C):
        """
        Return T such that C ~= T @ T.T.

        Uses Cholesky when possible. Falls back to an eigenvalue
        square root if C is positive semi-definite but singular or
        numerically nearly singular.
        """
        C = 0.5 * (C + C.T)

        try:
            return np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            evals, evecs = np.linalg.eigh(C)
            evals = np.clip(evals, 0.0, None)
            return evecs @ np.diag(np.sqrt(evals))


    def _generate_correlated_alms(self, C_ell, lmax, seed = None):
        """
        Generate correlated Gaussian harmonic coefficients using the
        Giannantonio et al. / Agora Appendix C construction.

        Parameters
        ----------
        C_ell : array
            Shape (Nf, Nf, lmax + 1). C_ell[i,j,l] is the desired
            cross-spectrum between fields i and j.
        lmax : int
            Maximum multipole.
        seed : int or None
            RNG seed.

        Returns
        -------
        alms : list
            List of length Nf containing healpy alm arrays.
        """
        rng = np.random.default_rng(seed)

        Nf = C_ell.shape[0]
        alms = [
            np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
            for _ in range(Nf)
        ]

        for ell in range(lmax + 1):
            C = C_ell[:, :, ell]

            if not np.any(C):
                continue

            T = self._matrix_sqrt(C)

            for m in range(ell + 1):
                idx = hp.Alm.getidx(lmax, ell, m)

                if m == 0:
                    # Real mode.
                    eta = rng.normal(size=Nf)
                else:
                    # Complex mode with <|eta|^2> = 1.
                    eta = (
                        rng.normal(size=Nf)
                        + 1j * rng.normal(size=Nf)
                    ) / np.sqrt(2.0)

                a_lm = T @ eta

                for i in range(Nf):
                    alms[i][idx] = a_lm[i]

        return alms


    def make_map(self, NSIDE, seed = None, lmax = None, pixwin = False):

        r"""
        Generate a Gaussian multifrequency map realization.
        
        Parameters
        ----------
        NSIDE : int
            HEALPix resolution parameter.
        seed : int, optional
            Random-number seed.
        lmax : int, optional
            Maximum multipole. Defaults to ``3 * NSIDE - 1``.
        pixwin : bool, optional
            Whether to include the HEALPix pixel window in map synthesis.
        
        Returns
        -------
        Maps : numpy.ndarray
            Array of frequency maps with shape
            ``(n_frequency, hp.nside2npix(NSIDE))``.
        """

        freq = self.freq
        ellmax_default = 3 * NSIDE - 1

        if seed is not None:
            assert isinstance(seed, int), "Seed has to be an integer"

        if lmax is not None:
            assert isinstance(lmax, int), "lmax has to be an integer"
        else:
            lmax = ellmax_default

        ell   = np.arange(lmax + 1)
        C_ell = np.sum([c.powermatrix(ell, freq) for c in self.Components], axis = 0)

        C_ell[:, :, :2] = 0.0

        alms = self._generate_correlated_alms(C_ell = C_ell,lmax = lmax,seed = seed)

        Maps = np.array([sht.alm2map(alm, NSIDE, lmax = lmax, pixwin = pixwin) for alm in alms])

        return Maps


class SurveyMVtSZMaker(MVtSZMaker, BaseSimMap):

    r"""
    Survey thermal-SZ ILC with Gaussian map-simulation support.
    
    This class combines :class:`MVtSZMaker` with
    :class:`BaseSimMap`; concrete subclasses specify beams and noise.
    """
    pass

class PlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Planck thermal-SZ ILC and multifrequency map simulator.
    """
    Beam       = BeamPlanck()
    Components = BASE_FOREGROUND + [NoisePlanck()]


class SPT3GtSZMaker(SurveyMVtSZMaker):

    r"""
    SPT-3G thermal-SZ ILC and multifrequency map simulator.
    """
    Beam       = BeamSPT()
    Components = BASE_FOREGROUND + [NoiseSPT3G()]


class ACTDR6tSZMaker(SurveyMVtSZMaker):

    r"""
    ACT DR6 thermal-SZ ILC and multifrequency map simulator.
    """
    Beam       = BeamACT()
    Components = BASE_FOREGROUND + [NoiseACTDR6()]


class SOtSZMaker(SurveyMVtSZMaker):

    r"""
    Simons Observatory thermal-SZ ILC and map simulator.
    """
    Beam       = BeamSO()
    Components = BASE_FOREGROUND + [NoiseSO()]


class ASOtSZMaker(SurveyMVtSZMaker):

    r"""
    Advanced Simons Observatory thermal-SZ ILC and map simulator.
    """
    Beam       = BeamASO()
    Components = BASE_FOREGROUND + [NoiseASO()]


class S4WidetSZMaker(SurveyMVtSZMaker):

    r"""
    CMB-S4 wide thermal-SZ ILC and map simulator.
    """
    Beam       = BeamS4Wide()
    Components = BASE_FOREGROUND + [NoiseS4Wide()]


class SPT3GPlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Joint SPT-3G and Planck thermal-SZ ILC and map simulator.
    """
    Beam       = BeamSPT() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSPT3G() + NoisePlanck()]


class ACTDR6PlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Joint ACT DR6 and Planck thermal-SZ ILC and map simulator.
    """
    Beam       = BeamACT() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseACTDR6() + NoisePlanck()]


class SOPlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Joint Simons Observatory and Planck thermal-SZ ILC.
    """
    Beam       = BeamSO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSO() + NoisePlanck()]


class ASOPlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Joint Advanced Simons Observatory and Planck thermal-SZ ILC.
    """
    Beam       = BeamASO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseASO() + NoisePlanck()]


class SPT3GASOPlancktSZMaker(SurveyMVtSZMaker):

    r"""
    Joint SPT-3G, Advanced Simons Observatory, and Planck thermal-SZ
    ILC and multifrequency map simulator.
    """
    Beam       = BeamSPT() + BeamASO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSPT3G() + NoiseASO() + NoisePlanck()]