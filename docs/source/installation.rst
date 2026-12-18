Installation
============

There is currently no support for PyPi or conda, so you (unfortunately) need to install from source.
To install the package, run the following command:

.. code-block:: bash

    pip install git+https://github.com/DhayaaAnbajagane/Vaanam.git

or alternatively you can download the repo yourself and set it up,

.. code-block:: bash
    
    git clone https://github.com/DhayaaAnbajagane/Vaanam.git
    cd Vaanam
    pip install -e .

This will keep the source files in the location you git clone'd from.

Faster transforms (optional)
----------------------------

All spherical-harmonic transforms in Vaanam go through ``Vaanam.utils.sht``, which uses
`ducc0 <https://pypi.org/project/ducc0/>`_ if it is installed and ``healpy`` otherwise.
The ``ducc0`` transforms are 1.5 to 4 times faster for maps with ``NSIDE >= 512``, and the
two backends give the same results to floating-point precision. To use it, run

.. code-block:: bash

    pip install ducc0

or install Vaanam with ``pip install -e ".[fast]"``. The backend can be switched at any
time, for example to run a routine on ``healpy``:

.. code-block:: python

    from Vaanam.utils import sht

    with sht.use_backend('healpy'):
        kappa = Runner.process(shells)

See ``examples/11_SHT_Backends.ipynb`` for a comparison of the two backends.