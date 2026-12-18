Quickstart
==========

Weak lensing
------------

.. code-block:: python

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

CMB lensing
-----------

.. code-block:: python

    import itertools

    #Shell spectra (auto + cross, non-Limber) for all shells, simulated and generated.
    #Any user-supplied banded array works too; CCL is only imported for this helper.
    cls = vnm.utils.shell_cls_ccl(ccl_cosmo, z_bin_edges, lmax = 3*NSIDE - 1, n_band = 8)

    #Extend the simulated shells (the first n_base of z_bin_edges) to last scattering,
    #conditioning each new lognormal shell on the shells within 400 Mpc/h
    Ext    = vnm.Kappa.ConditionalLognormalShells(cls, z_bin_edges, n_base, Om, h, corr_length = 400., seed = 42)
    shells = lambda: itertools.chain(iter(d), Ext.iterate(d))   #generated shells are never stored

    #Born CMB convergence ...
    kappa  = vnm.Kappa.MakeKappaMap(Om, h, w0, wa, z_bin_edges, z_source = 1100).process(shells())

    #... or multi-plane ray tracing to z* = 1100, and lensed T/Q/U
    RT     = vnm.Kappa.MakeRayTracedShells(Om, h, w0, wa, z_bin_edges, NSIDE, source_shells = None, z_sources = [1100],
                                           outputs = ('kappa', 'beta', 'rotation'))
    out    = RT.process(shells())
    TQU    = vnm.CMB.MakeLensedCMB(cls = unlensed_cls, seed = 42).process(out['theta'][0], out['phi'][0], out['rotation'][0])

See the `/examples <https://github.com/DhayaaAnbajagane/Vaanam/blob/main/examples/>`_ folder in the Github repo for more notebooks demonstrating how to use the code for different applications, including ``10_CMB_Lensing.ipynb`` for a full CMB lensing walkthrough on an Ulagam simulation.
