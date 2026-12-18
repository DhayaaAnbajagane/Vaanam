<p>&nbsp;</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/source/LOGO_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/source/LOGO_light.png">
  <img alt="Logo" src="docs/source/LOGO_dark.png" title="Logo">
</picture>
<p>&nbsp;</p>
<p>&nbsp;</p>

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Documentation Status](https://img.shields.io/readthedocs/vaanam?color=blue)](https://vaanam.readthedocs.io/en/latest)

## Overview

`Vaanam` (_pronounced "Vaa-num", named after the Tamil word for sky_) is a codebase for producing mock skies from simulations. The first two symbols in the logo are the letters for "Vaa", and not the greek symbol for pi.


## Features

- **Mock skies**: Generate lensing, millimeter-wave, and X-ray observables from simulations


- **Particles and catalogs**: Work directly with particle catalogs to create lightcones, or similarly work with halo catalogs to generate lightcones or produce other fields.


- **CMB lensing**: Extend a simulated lightcone to last scattering with conditionally sampled lognormal shells, compute the Born or full-sky multi-plane ray-traced convergence, shear and image rotation, and lens CMB temperature and polarization maps.


- **Parallelized and fast**: Map-making steps are parallelized under joblib, ray tracing and lensing run in compiled numba kernels, and spherical-harmonic transforms can use ducc0 for a further speed-up (see below).


A detailed documentation is available at [readthedocs](https://Vaanam.readthedocs.io/en/latest).

## Environment

The ```Vaanam``` pipeline is designed to have minimal dependencies on external packages. The ```environment.yaml``` file can be used to create an environment that contains all necessary packages prior to your installation. Vaanam works with numpy 1.21 or later, including numpy 2. The ```environment.yaml``` file uses only the conda-forge channel and lets it pick a consistent numpy: numpy 2 on Python 3.10 and later, and numpy 1.26 on Python 3.9, whose last conda-forge builds of ```astropy``` are compiled against numpy 1.

The extended install, ```pip install -e ".[ext]"```, adds the optional dependencies: ```ducc0``` (faster transforms) and ```pyccl>=3``` (for the CCL helpers). Since ```pip``` builds CCL from source, we recommend installing ```pyccl``` from conda-forge (```conda install -c conda-forge 'pyccl>=3'```), as the ```environment.yaml``` file does.


## Installation

The package can be installed directly from source, by running the following command:

```bash
pip install git+https://github.com/DhayaaAnbajagane/Vaanam.git
```

or alternatively you can download the repo yourself and set it up,

```bash
git clone https://github.com/DhayaaAnbajagane/Vaanam.git
cd Vaanam
pip install -e .
```

The latter will keep the source files in the location you git cloned from, and is useful if you are developing on the pipeline and are making frequent edits to it.

All spherical-harmonic transforms go through ```Vaanam.utils.sht```, which uses [ducc0](https://pypi.org/project/ducc0/) if it is installed (1.5 to 4 times faster for maps with NSIDE >= 512) and ```healpy``` otherwise. Install it with ```pip install ducc0``` (or use the extended install, ```pip install -e ".[ext]"```). The two backends give the same results to floating-point precision, and you can switch between them at any time, e.g. ```with Vaanam.utils.sht.use_backend('healpy'): ...```. See ```examples/11_SHT_Backends.ipynb```.


## Quickstart

```python
import Vaanam as vnm

#Make convergence shells from density shells
d      = ... #Load density shell
Runner = vnm.Kappa.MakeKappaShells(Om, h, w0, wa = 0.0, z_bin_edges = z_bin_edges, 
                                   n_jobs = 24, max_nbytes = None)
kappa  = Runner.process(d)

#Make convergence bins according to the provided n_of_z.
#z_in_center is the redshift of the n_of_z, while z_bin_edges
#are the edges of the kappa shells being provided.
Runner = vnm.Kappa.MakeKappaBins(n_of_z, z_in_center, z_bin_edges, NSIDE = ...)
kbin   = Runner.process(kappa)
```

### CMB lensing

```python
import itertools

#Shell spectra (auto + cross, non-Limber) for all shells, simulated and generated.
#Any user-supplied banded array works too; CCL is only imported for this helper.
cls = vnm.utils.shell_cls_ccl(ccl_cosmo, z_bin_edges, lmax = 3*NSIDE - 1, n_band = 8)

#Extend the simulated shells (the first n_base of z_bin_edges) to last scattering,
#conditioning each new lognormal shell on the shells within 400 Mpc/h (Fusari+ 2026)
Ext    = vnm.Kappa.ConditionalLognormalShells(cls, z_bin_edges, n_base, Om, h, corr_length = 400., seed = 42)
shells = lambda: itertools.chain(iter(d), Ext.iterate(d))   #generated shells are never stored

#Born CMB convergence ...
kappa  = vnm.Kappa.MakeKappaMap(Om, h, w0, wa, z_bin_edges, z_source = 1100).process(shells())

#... or multi-plane ray tracing (Broxterman+ 2024, Sec 2) to z* = 1100, and lensed T/Q/U
RT     = vnm.Kappa.MakeRayTracedShells(Om, h, w0, wa, z_bin_edges, NSIDE, source_shells = None, z_sources = [1100],
                                       outputs = ('kappa', 'beta', 'rotation'))
out    = RT.process(shells())
TQU    = vnm.CMB.MakeLensedCMB(cls = unlensed_cls, seed = 42).process(out['theta'][0], out['phi'][0], out['rotation'][0])
```

See ```examples/10_CMB_Lensing.ipynb``` for a full walkthrough on an Ulagam simulation, including validation against theory.

See the ```/examples``` folder for more notebooks demonstrating how to use the code for different applications. Many examples rely on inputs from other public simulation suites, which you would need to download. See the notebooks for more details.

## Attribution

If you use this code or derivatives of it, please cite [Anbajagane 2026](https://arxiv.org/abs/2607.06692).

```bibtex
@ARTICLE{Anbajagane:2026:Vaanam,
       author = {{Anbajagane}, Dhayaa},
        title = "{Primordial Physics in the Nonlinear Universe: Towards particle constraints using the Weak lensing, Thermal SZ, and X-ray fields}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics - Cosmology and Nongalactic Astrophysics},
         year = 2026,
        month = jul,
          eid = {arXiv:2607.06692},
        pages = {arXiv:2607.06692},
archivePrefix = {arXiv},
       eprint = {2607.06692},
 primaryClass = {astro-ph.CO},
          url = {https://arxiv.org/abs/2607.06692}
}
```

## Contact

Please contact Dhayaa Anbajagane (dhayaacosmo at gmail dot com) for any questions on the pipeline (or bugs that you find!)