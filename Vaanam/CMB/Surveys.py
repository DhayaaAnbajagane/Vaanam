import numpy as np
import healpy as hp
from scipy import linalg

from .Noise import NoisePlanck, NoiseSPT3G, NoiseACTDR6, NoiseSO, NoiseASO, NoiseS4Wide
from .Foregrounds.Analytic import (CMBLensedTemperatureP18, kSZG15, RadioG15, 
                                   InfraredClusteredG15, InfraredPoissonG15)
from .Beam import BeamSPT, BeamSO, BeamASO, BeamPlanck, BeamS4Wide, BeamACT
from .ILC import MVtSZMaker, BaseILC

BASE_FOREGROUND = [CMBLensedTemperatureP18(), InfraredClusteredG15(), 
                   InfraredPoissonG15(), RadioG15(), kSZG15()]


class BaseSimMap(BaseILC):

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

        Maps = np.array([hp.alm2map(alm, NSIDE, lmax = lmax, pixwin = pixwin) for alm in alms])

        return Maps


class SurveyMVtSZMaker(MVtSZMaker, BaseSimMap):
    pass

class PlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamPlanck()
    Components = BASE_FOREGROUND + [NoisePlanck()]


class SPT3GtSZMaker(SurveyMVtSZMaker):
    Beam       = BeamSPT()
    Components = BASE_FOREGROUND + [NoiseSPT3G()]


class ACTDR6tSZMaker(SurveyMVtSZMaker):
    Beam       = BeamACT()
    Components = BASE_FOREGROUND + [NoiseACTDR6()]


class SOtSZMaker(SurveyMVtSZMaker):
    Beam       = BeamSO()
    Components = BASE_FOREGROUND + [NoiseSO()]


class ASOtSZMaker(SurveyMVtSZMaker):
    Beam       = BeamASO()
    Components = BASE_FOREGROUND + [NoiseASO()]


class S4WidetSZMaker(SurveyMVtSZMaker):
    Beam       = BeamS4Wide()
    Components = BASE_FOREGROUND + [NoiseS4Wide()]


class SPT3GPlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamSPT() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSPT3G() + NoisePlanck()]


class ACTDR6PlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamACT() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseACTDR6() + NoisePlanck()]


class SOPlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamSO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSO() + NoisePlanck()]


class ASOPlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamASO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseASO() + NoisePlanck()]


class SPT3GASOPlancktSZMaker(SurveyMVtSZMaker):
    Beam       = BeamSPT() + BeamASO() + BeamPlanck()
    Components = BASE_FOREGROUND + [NoiseSPT3G() + NoiseASO() + NoisePlanck()]