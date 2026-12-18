"""Tests for the optional CCL dependency, in ``utils/_ccl.py`` and ``CMB/Foregrounds/Radio.py``.

Test index:
    test_import_pyccl_missing: a clear ImportError when pyccl is not installed.
    test_import_pyccl_rejects_old_versions: a clear ImportError for pyccl < 3.
    test_radio_luminosity_functions: the FRI and FRII luminosity functions give positive,
    finite number densities and biases, with a user cosmology and with the default one.
    Skipped without pyccl >= 3.
"""

import sys, types

import numpy as np
import pytest

from Vaanam.utils._ccl import import_pyccl


def _has_ccl3():
    try:
        import pyccl
    except ImportError:
        return False
    return int(pyccl.__version__.split('.')[0]) >= 3


def test_import_pyccl_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pyccl', None)        #makes `import pyccl` raise ImportError
    with pytest.raises(ImportError, match = 'pyccl >= 3'):
        import_pyccl('a test')


def test_import_pyccl_rejects_old_versions(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pyccl', types.SimpleNamespace(__version__ = '2.1.0'))
    with pytest.raises(ImportError, match = 'pyccl 2.1.0 is installed'):
        import_pyccl('a test')


@pytest.mark.skipif(not _has_ccl3(), reason = 'needs pyccl >= 3')
def test_radio_luminosity_functions():
    import pyccl as ccl
    from Vaanam.CMB.Foregrounds import Radio

    cosmo = ccl.Cosmology(Omega_c = 0.26, Omega_b = 0.049, h = 0.7, sigma8 = 0.8, n_s = 0.96)
    for L in [Radio.L21FRILuminosity(cosmo), Radio.L21FRIILuminosity(cosmo), Radio.L21FRILuminosity()]:
        for z in [0.3, 1.0]:
            n, b = L.number_density(z), L.bias_effective(z)
            assert np.isfinite(n) and n > 0
            assert np.isfinite(b) and b > 0
