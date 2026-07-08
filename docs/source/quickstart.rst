Quickstart
============

.. code-block:: python
    
    import Vaanam as Vnm

    #Add the healpix map and the lightcone halo catalog into the respective data objects
    Shell   = bfg.utils.LightconeShell(map = HealpixMap, cosmo = cosmo_dict)
    Catalog = bfg.utils.HaloLightConeCatalog(ra = ra, dec = dec, M = M200c, z = z, cdelta = c200c)

    #Define a cosmology object, to be used in all profile calculations
    cosmo   = ccl.Cosmology(Omega_c = 0.26, h = 0.7, Omega_b = 0.04, sigma8 = 0.8, n_s = 0.96)
    

See the `/examples <https://github.com/DhayaaAnbajagane/Vaanam/blob/main/examples/>`_ folder in the Github repo for more notebooks demonstrating how to use the code for different applications.
