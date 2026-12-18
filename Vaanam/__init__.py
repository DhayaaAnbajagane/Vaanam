"""
Vaanam: multiwavelength mock skies from simulations.

Vaanam (pronounced "Vaa-num", the Tamil word for sky) turns simulation outputs, such as
density shells, particle lightcones and halo catalogs, into full-sky HEALPix maps of
lensing, millimeter-wave and X-ray observables. The package is organized as:

- :mod:`Vaanam.Kappa`: weak-lensing convergence and shear from density shells, with Born or
  multi-plane ray tracing, intrinsic alignments, source clustering, reduced shear, and the
  extension of a lightcone to last scattering for CMB lensing.
- :mod:`Vaanam.CMB`: millimeter-wave skies, including SEDs, beams, instrument noise,
  foregrounds, survey configurations, ILC component separation and lensed CMB maps.
- :mod:`Vaanam.Xray`: X-ray emissivity, bandpasses, AGN populations and photon counts.
- :mod:`Vaanam.Halo` and :mod:`Vaanam.Particles`: lightcones and number-density shells built
  from halo and particle catalogs.
- :mod:`Vaanam.utils`: shared tools, including spherical-harmonic transforms (healpy or
  ducc0), map operations, lognormal fields, sampling, and readers for simulation outputs.

See the Quickstart for examples.
"""

from . import Kappa, Halo, CMB, Particles, Xray
from . import utils
