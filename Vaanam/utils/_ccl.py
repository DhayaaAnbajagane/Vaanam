r"""
Lazy import of the optional dependency ``pyccl``.

Only a few routines use CCL (e.g. :func:`Vaanam.utils.shell_cls_ccl` and the radio
source luminosity functions in :mod:`Vaanam.CMB.Foregrounds.Radio`), so it is
imported when they are called. They use the CCL v3 interface.
"""

_HINT = ("Install it with `conda install -c conda-forge 'pyccl>=3'` (recommended), "
         "or `pip install 'pyccl>=3'`, which builds CCL from source.")


def import_pyccl(purpose = None):
    r"""
    Import and return :mod:`pyccl`, checking that it is version 3 or later.

    Parameters
    ----------
    purpose : str, optional
        What CCL is needed for, quoted in the error message, e.g. ``'a halo mass
        function'`` so users know they can instead supply their own routine.

    Raises
    ------
    ImportError
        If pyccl is not installed or is older than version 3.
    """
    need = 'pyccl >= 3' + ('' if purpose is None else f' (for {purpose})')
    try:
        import pyccl
    except ImportError as e:
        raise ImportError(f"This routine needs {need}, which is not installed. " + _HINT) from e

    major = int(str(pyccl.__version__).split('.')[0])
    if major < 3:
        raise ImportError(f"This routine needs {need}, but pyccl {pyccl.__version__} is installed. " + _HINT)

    return pyccl
