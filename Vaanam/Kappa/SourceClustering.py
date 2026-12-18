"""
Source-clustering corrections to tomographic convergence and shear-noise maps.

:class:`MakeKappaBinsSC` weights the shear of each shell by the local source density when
forming tomographic bins, and :class:`MakeNoiseSC` modulates shear-noise maps by the source
clustering.
"""

from ..utils import MakeTomographicBins, kappa_to_shear, shear_to_kappa
import numpy as np
import joblib
import gc, os

__all__ = ['MakeKappaBinsSC', 'MakeNoiseSC']

class MakeKappaBinsSC(MakeTomographicBins):
    r"""
    Construct source-clustering-corrected tomographic convergence maps.

    Each convergence shell is first converted to a shear field. For every
    output tomographic bin, the shell shear is weighted by the source-redshift
    distribution and by the local source-density modulation. The weighted
    shear is then normalized and converted back into an E-mode convergence
    map.

    Parameters
    ----------
    n_of_z : array_like
        Discretized source-redshift weights for the output tomographic bins.
        The last dimension must correspond to the input radial shells.
    z_in_center : array_like
        Redshift centers of the input radial shells.
    z_out_edges : array_like
        Redshift edges defining the output tomographic bins.
    source_galaxy_bias : float or array_like
        Linear source-galaxy bias. A scalar applies the same value throughout;
        an array must contain one value for each input shell.
    NSIDE : int, optional
        HEALPix resolution parameter of the input and output maps.
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all CPUs available
        to the job. Each worker converts one shell to shear and needs about
        4 GB at ``NSIDE = 2048`` (scaling with the number of pixels), so choose
        ``n_jobs`` to fit the available memory.
    tmp_path : str, optional
        Directory used to store temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which arrays are memory mapped by joblib.
    verbose : int, optional
        Verbosity level passed to the parallel executor.

    Notes
    -----
    For tomographic bin :math:`a` and radial shell :math:`i`, the source
    clustering weight is proportional to

    .. math::

        w_{ai}(\hat{\mathbf{n}})
        = n_a(z_i)\left[1+b_i\delta_i(\hat{\mathbf{n}})\right].

    The correction is applied to the shear field rather than directly to the
    convergence field.
    """

    def __init__(self, n_of_z, z_in_center, z_out_edges, source_galaxy_bias, 
                 NSIDE = None, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):
        r"""
        Initialize the source-clustering tomographic projection.

        Parameters
        ----------
        n_of_z : array_like
            Discretized source-redshift weights for each tomographic bin.
        z_in_center : array_like
            Redshift centers of the input shells.
        z_out_edges : array_like
            Redshift edges of the output tomographic bins.
        source_galaxy_bias : float or array_like
            Linear bias used to modulate the source density by the matter
            density contrast.
        NSIDE : int, optional
            HEALPix resolution parameter.
        n_jobs : int, optional
            Number of parallel workers. A value of ``-1`` uses all CPUs
            available to the job. Each worker needs about 4 GB at
            ``NSIDE = 2048``; see the class documentation.
        tmp_path : str, optional
            Directory used for temporary memory-mapped arrays.
        max_nbytes : int or str, optional
            Size threshold above which arrays are memory mapped by joblib.
        verbose : int, optional
            Verbosity level passed to the parallel executor.
        """

        self.bias = source_galaxy_bias #Either single number used for all shells, or a redshift-dependent number
        
        super().__init__(n_of_z, z_in_center, z_out_edges, NSIDE, n_jobs, tmp_path, max_nbytes, verbose)

        #Base class defaults to n_jobs = n_bins, but we neeed more for this task.
        #(loky's count respects the CPUs given to the job, unlike os.cpu_count)
        self.n_jobs = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()
    

    def process(self, kappa_shells, density_shells):
        r"""
        Project convergence shells into source-clustered tomographic maps.

        The convergence in each radial shell is converted to shear, weighted
        by both the source-redshift distribution and the density-dependent
        source abundance, and accumulated into the configured tomographic
        bins. The normalized shear maps are finally converted back to E-mode
        convergence maps.

        Parameters
        ----------
        kappa_shells : array_like
            Curved-sky convergence shells with shape ``(n_shells, n_pix)``.
        density_shells : array_like
            Matter-density contrast shells with the same shape and radial
            ordering as ``kappa_shells``.

        Returns
        -------
        k : numpy.ndarray
            Source-clustering-corrected convergence maps with shape
            ``(n_tomographic_bins, n_pix)``.
        d : numpy.ndarray
            Accumulated source-density weights for each tomographic bin and
            pixel, with the same shape as ``k``.

        Notes
        -----
        Temporary shell and intermediate shear arrays are stored in
        ``self.tmp_path`` and memory mapped while the calculation is running.
        """

        #Check if input bias is consistent with shells
        if isinstance(self.bias, (float, int),):
            self.bias = np.ones(kappa_shells.shape[0]) * self.bias

        elif isinstance(self.bias, (list, np.ndarray),):
            assert kappa_shells.shape[0] == len(self.bias), "The number of bins for n(z) is different from number of bias values"

        
        assert kappa_shells.shape == density_shells.shape, f"Density shape ({density_shells.shape}) not the same as Kappa shape ({kappa_shells.shape})"
        
        
        shape = kappa_shells.shape
        kpath = self.tmp_path + '/tmp_kshells_%d.npy' % np.random.randint(2**60)
        np.save(kpath, kappa_shells); del kappa_shells; gc.collect()

        dpath = self.tmp_path + '/tmp_dshells_%d.npy' % np.random.randint(2**60)
        np.save(dpath, density_shells); del density_shells; gc.collect()

        SAVEINT = np.random.randint(2**60)

        #First convert kappa to gamma since source clustering needs 
        #to be applied to the shear field, not the convergence field.
        def convert_kappa(i):
            r"""Convert one convergence shell to shear and save it to disk."""
            
            k      = np.load(kpath, mmap_mode = 'r')[i]
            g1, g2 = kappa_to_shear(k, np.zeros_like(k)); del k; gc.collect()

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{i}.npy'
            np.save(rpath, np.vstack([g1, g2]))

            return i

        
        oshape = (len(self.n_of_z), shape[1])
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy', np.zeros(oshape, dtype = float))
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy', np.zeros(oshape, dtype = float))
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy', np.zeros(oshape, dtype = float))


        density_shells = np.load(dpath, mmap_mode = 'r')
        inds_array     = np.array_split(np.arange(shape[0]), np.arange(0, shape[0], self.n_jobs)[1:])
        
        for inds in inds_array:
            
            #First convert some kappas to g1, g2 on disk
            with joblib.parallel_backend("loky"):
                self.JoblibParallel([joblib.delayed(convert_kappa)(i) for i in inds])

            g1 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy', mmap_mode = 'r+')
            g2 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy', mmap_mode = 'r+')
            d  = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy', mmap_mode = 'r+')

            for k_i in inds:
                gpath   = self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{k_i}.npy'
                gamma12 = np.load(gpath, mmap_mode = 'r')           

                for i in range(oshape[0]):
                    weights = self.n_of_z[i]
                
                    w_i    = weights[k_i] * (1 + self.bias[i] * density_shells[k_i])
                    g1[i] += gamma12[0] * w_i
                    g2[i] += gamma12[1] * w_i
                    d[i]  += w_i

                del w_i, gamma12
                os.remove(gpath)

            del g1, g2, d; gc.collect()

        #Now cleanup the density shells and the shear shells
        os.remove(dpath)
        os.remove(kpath)

        #Don't mmap these, because we need to use them as actual outputs now.
        #Memory should be fine since it's just N_tomobin ~ 5 arrays, not N_shells ~ 100 
        g1 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy')
        g2 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy')
        d  = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy')

        g1 /= d
        g2 /= d

        #convert g1, g2 back to kappa in parallel
        def convert_g2k(i): return shear_to_kappa(g1[i], g2[i])[0]
        with joblib.parallel_backend("loky"):
            self.n_jobs = np.min([len(self.n_of_z), self.n_jobs]) #Rewrite n_jobs for this step
            k = np.array(self.JoblibParallel([joblib.delayed(convert_g2k)(i) for i in range(len(self.n_of_z))]))

        #Clean up the remaining intermediate outputs
        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy')
        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy')
        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy')

        return k, d


class MakeNoiseSC(object):
    r"""
    Modulate tomographic shear-noise maps by source clustering.

    The default behavior rescales the shear noise in each pixel by the inverse
    square root of the supplied source-density weight. The ``'AM'`` option
    instead rank-orders the existing noise values according to a number-count
    map and remaps those ranks onto the ordering of the source-density weights.

    Parameters
    ----------
    method : {None, 'AM'}, optional
        Source-clustering prescription. Use ``'AM'`` for the rank-order
        abundance-matching procedure; any other value applies inverse-square-
        root density rescaling.
    """

    def __init__(self, method = None):
        r"""
        Initialize the source-clustering noise prescription.

        Parameters
        ----------
        method : {None, 'AM'}, optional
            Procedure used to correlate the shape-noise amplitude with source
            density.
        """

        self.method = method

    def process(self, gamma1_noise, gamma2_noise, density_weights, n_map = None):
        '''
        No need to parallelize this function since it doesn't loop over N shells anywhere.
        So it's already a quick calculation
        '''

        for i in range(len(gamma1_noise)):

            if self.method == 'AM':
                assert n_map is not None, "n_map must be provided if method == 'AM'."

                n_map_mask = n_map[i] != 0

                n_order = np.argsort(n_map[i][n_map_mask])
                d_order = np.argsort(np.argsort(density_weights[i][n_map_mask]))
                
                gamma1_noise[i, n_map_mask] = gamma1_noise[i, n_map_mask][n_order][d_order]
                gamma2_noise[i, n_map_mask] = gamma2_noise[i, n_map_mask][n_order][d_order]

            else:
                f = 1./np.sqrt(density_weights[i])
                gamma1_noise[i] *= f
                gamma2_noise[i] *= f

        return gamma1_noise, gamma2_noise
