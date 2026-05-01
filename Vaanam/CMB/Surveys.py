import numpy as np
import healpy as hp
from scipy import linalg

from .Noise import NoisePlanck, NoiseSPT3G, NoiseACTDR6, NoiseSO, NoiseASO, NoiseS4Wide
from .Foregrounds.Analytic import (CMBLensedTemperatureP18, kSZG15, RadioG15, 
                                   InfraredClusteredG15, InfraredPoissonG15)
from .Beam import BeamSPT, BeamSO, BeamASO, BeamPlanck, BeamS4Wide, BeamACT
from .ILC import MVtSZMaker


class PlancktSZMaker(MVtSZMaker):
    Beam       = BeamPlanck()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoisePlanck()]


class SPT3GtSZMaker(MVtSZMaker):
    Beam       = BeamSPT()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseSPT3G()]


class ACTDR6tSZMaker(MVtSZMaker):
    Beam       = BeamACT()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseACTDR6()]


class SOtSZMaker(MVtSZMaker):
    Beam       = BeamSO()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseSO()]


class ASOtSZMaker(MVtSZMaker):
    Beam       = BeamASO()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseASO()]


class S4WidetSZMaker(MVtSZMaker):
    Beam       = BeamS4Wide()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseS4Wide()]


class SPT3GPlancktSZMaker(MVtSZMaker):
    Beam       = BeamSPT() + BeamPlanck()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseSPT3G() + NoisePlanck()]


class ACTDR6PlancktSZMaker(MVtSZMaker):
    Beam       = BeamACT() + BeamPlanck()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseACTDR6() + NoisePlanck()]


class SOPlancktSZMaker(MVtSZMaker):
    Beam       = BeamSO() + BeamPlanck()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseSO() + NoisePlanck()]


class ASOPlancktSZMaker(MVtSZMaker):
    Beam       = BeamASO() + BeamPlanck()
    Components = [CMBLensedTemperatureP18(), InfraredClusteredG15(), InfraredPoissonG15(), RadioG15(), NoiseASO() + NoisePlanck()]