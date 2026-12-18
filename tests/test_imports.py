"""Import tests for the whole package.

Test index:
    test_explicit_module_imports: each public module and submodule imports cleanly.
    test_walk_all_vaanam_modules_import_cleanly: every module found under Vaanam imports cleanly.
"""

import importlib
import pkgutil

import pytest

import Vaanam


EXPLICIT_MODULES = [
    # Package root
    "Vaanam",

    # Top-level subpackages
    "Vaanam.CMB",
    "Vaanam.Halo",
    "Vaanam.Kappa",
    "Vaanam.Particles",
    "Vaanam.Xray",
    "Vaanam.utils",

    # CMB
    "Vaanam.CMB.Beam",
    "Vaanam.CMB.ILC",
    "Vaanam.CMB.Noise",
    "Vaanam.CMB.SED",
    "Vaanam.CMB.Surveys",
    "Vaanam.CMB.Lensing",
    "Vaanam.CMB.constants",

    # CMB foregrounds
    "Vaanam.CMB.Foregrounds",
    "Vaanam.CMB.Foregrounds.Analytic",
    "Vaanam.CMB.Foregrounds.Radio",
    "Vaanam.CMB.Foregrounds.Simulation",

    # Halo
    "Vaanam.Halo.HaloLightcone",

    # Kappa
    "Vaanam.Kappa.IntrinsicAlignments",
    "Vaanam.Kappa.Kappa",
    "Vaanam.Kappa.RayTracing",
    "Vaanam.Kappa._raytrace_kernels",
    "Vaanam.Kappa.ShellExtension",
    "Vaanam.Kappa.ReducedShear",
    "Vaanam.Kappa.SourceClustering",

    # Particles
    "Vaanam.Particles.ParticleLightcone",

    # Xray
    "Vaanam.Xray.AGN",
    "Vaanam.Xray.Bandpass",
    "Vaanam.Xray.Counts",
    "Vaanam.Xray.Emissivity",
    "Vaanam.Xray.Surveys",

    # utils
    "Vaanam.utils.Base",
    "Vaanam.utils.Transfer",
    "Vaanam.utils.erosita",
    "Vaanam.utils.lensing",
    "Vaanam.utils.lognormal",
    "Vaanam.utils.shellspectra",
    "Vaanam.utils.sht",
    "Vaanam.utils.mapops",
    "Vaanam.utils.pkdgrav",
    "Vaanam.utils.rockstar",
    "Vaanam.utils.sampling",
]


@pytest.mark.parametrize("module_name", EXPLICIT_MODULES)
def test_explicit_module_imports(module_name):
    """Check that the public modules/submodules import cleanly."""
    importlib.import_module(module_name)


def test_walk_all_vaanam_modules_import_cleanly():
    """Import every discoverable Python module under Vaanam.

    This catches files that were added to the package but not added to
    EXPLICIT_MODULES above.
    """
    failures = []

    for modinfo in pkgutil.walk_packages(Vaanam.__path__, prefix="Vaanam."):
        module_name = modinfo.name

        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failures.append((module_name, type(exc).__name__, str(exc)))

    assert not failures, _format_import_failures(failures)


def _format_import_failures(failures):
    lines = ["The following Vaanam modules failed to import:"]
    for module_name, exc_type, message in failures:
        lines.append(f"  - {module_name}: {exc_type}: {message}")
    return "\n".join(lines)