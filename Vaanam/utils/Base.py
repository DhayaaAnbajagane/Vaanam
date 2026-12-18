"""
Base classes for parallel processing of maps and for tomographic binning.

:class:`BaseMemmapParallel` configures joblib parallelism with memory-mapped arrays and is
the parent class of many map makers in Vaanam. :class:`MakeTomographicBins` combines radial
shell maps into tomographic bins, using :func:`integrated_weights` to integrate the redshift
distributions over the shells.
"""

import numpy as np
import healpy as hp
import joblib, os, gc
from scipy import interpolate

__all__ = ['integrated_weights', 'BaseMemmapParallel', 'MakeTomographicBins']

def integrated_weights(nz_input, z_in_center, z_out_edges):
    """
    Takes input n(z) sampled at z_in_center
    and provides properly integrated weights
    within each of the z-bins
    :param z_out_edges: new z values for n(z)
    :param z_in_center: original z values for n(z)
    :param nz_input: original n(z)
    :return: new n(z)
    """

    nz_input  = interpolate.interp1d(z_in_center, nz_input, kind = 'linear', bounds_error = False, fill_value = 0.)
    nz_output = nz_input(z_out_edges[1:]) * np.diff(z_out_edges)
    nz_output /= np.sum(nz_output)

    return nz_output


class BaseMemmapParallel(object):

    r"""
    Configure joblib parallel execution with memory-mapped array support.

    Parameters
    ----------
    n_jobs : int, optional
        Number of parallel workers. A value of ``-1`` uses all available CPUs.
    tmp_path : str, optional
        Directory used for temporary memory-mapped arrays. When omitted, the
        ``TMPDIR`` environment variable is used.
    max_nbytes : int or str, optional
        Size threshold above which joblib memory maps arrays.
    verbose : int, optional
        Verbosity level passed to :class:`joblib.Parallel`.

    Attributes
    ----------
    n_jobs : int
        Number of parallel workers.
    tmp_path : str
        Directory used for temporary files.
    max_nbytes : int or str
        Memory-mapping threshold.
    verbose : int
        Joblib verbosity level.
    """


    def __init__(self, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        '''
        Base class for initializing parallel functions with memory mapping
        '''

        self.n_jobs      = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()
        self.tmp_path    = os.environ['TMPDIR'] if tmp_path is None else tmp_path; print("TMP_PATH IS NOW", self.tmp_path) #Path to use for memmapping
        self.max_nbytes  = max_nbytes
        self.verbose     = verbose

    def JoblibParallel(self, jobs):

       r"""
       Execute delayed jobs using the configured parallel backend.

       Parameters
       ----------
       jobs : iterable
           Iterable of :func:`joblib.delayed` tasks.

       Returns
       -------
       results : list
           Results returned by the delayed tasks, in joblib output order.

       Notes
       -----
       Arrays larger than ``self.max_nbytes`` are memory mapped in read-only
       mode within ``self.tmp_path``.
       """


       Runner = joblib.Parallel(n_jobs      = self.n_jobs, 
                                verbose     = self.verbose, 
                                max_nbytes  = self.max_nbytes, #Max size before we start using memory mapping
                                temp_folder = self.tmp_path, #Temporary path used to store memmaped array
                                mmap_mode   = 'r')  #explicitly ask for 'r' mode so passed array can never be written into in parallel
       
       return Runner(jobs)
    

class MakeTomographicBins(BaseMemmapParallel):

    r"""
    Combine radial shell maps into source-redshift tomographic bins.

    Input redshift distributions are integrated over the supplied shell
    boundaries and normalized. Each output map is formed as the weighted sum
    of all input shell maps for one source sample.

    Parameters
    ----------
    n_of_z : array_like
        One or more source redshift distributions sampled at ``z_in_center``.
    z_in_center : array_like
        Redshifts at which the input distributions are sampled.
    z_out_edges : array_like
        Redshift edges of the input radial shell maps.
    NSIDE : int, optional
        HEALPix resolution parameter of the output maps. When omitted, the
        input resolution is preserved.
    n_jobs : int, optional
        Number of parallel workers.
    tmp_path : str, optional
        Directory used for temporary memory-mapped arrays.
    max_nbytes : int or str, optional
        Size threshold above which joblib memory maps arrays.
    verbose : int, optional
        Verbosity level passed to joblib.

    Attributes
    ----------
    n_of_z : numpy.ndarray
        Normalized shell-integrated weights for each tomographic sample.
    z_in_center : numpy.ndarray
        Sampling redshifts of the original distributions.
    z_out_edges : numpy.ndarray
        Radial-shell redshift edges.
    NSIDE : int or None
        Requested output HEALPix resolution.
    """


    def __init__(self, n_of_z, z_in_center, z_out_edges, NSIDE = None, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        '''
        n_of_z: n(z) distribution of the source galaxies
        z_in_center: the redshift of each point in n(z)
        z_out_edges: the start/end redshift of each shell in the output,
                     so of the kappa shells
        NSIDE      : NSIDE of the output map. If None then just use the default
                     If int then output map will be converted using hp.ud_grade()
        '''

        n_jobs = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()
        n_of_z = np.atleast_2d(n_of_z)

        super().__init__(n_jobs, tmp_path, max_nbytes,  verbose)

        self.NSIDE       = NSIDE
        self.n_of_z      = n_of_z
        self.z_in_center = z_in_center
        self.z_out_edges = z_out_edges
        self.n_jobs      = len(n_of_z) if len(n_of_z) < n_jobs else n_jobs #Don't want to run more processes than tomo bins
        self.n_of_z      = np.array([integrated_weights(self.n_of_z[i], z_in_center, z_out_edges) for i in range(len(self.n_of_z))]) #Integrated nz within our bin widths
        
        for n_i in range(self.n_of_z.shape[0]):
            assert np.all(self.n_of_z[n_i] >= 0), f"The {n_i+1}th bin has some negative values"
            assert np.sum(self.n_of_z[n_i]) != 0, f"The {n_i+1}th bin has only negative values"

    def process(self, shells):

        r"""
        Form tomographic maps by weighting and summing radial shell maps.

        Parameters
        ----------
        shells : array_like
            Radial shell maps with shape ``(n_shells, n_pixels)``. The number
            of shells must match the number of shell weights in ``self.n_of_z``.

        Returns
        -------
        tomo_bins : numpy.ndarray
            Tomographic maps with shape ``(n_tomographic_bins, n_pixels_out)``
            and ``float32`` dtype.

        Notes
        -----
        When ``self.NSIDE`` is specified and differs from the input
        resolution, each weighted map is converted with
        :func:`healpy.ud_grade`.
        """


        shape = shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, shells); del shells; gc.collect()

        def single_run(i):

            output  = 0
            weights = self.n_of_z[i]

            s = np.load(path, mmap_mode = 'r')
            for k_i in range(s.shape[0]):                
                output += s[k_i]*weights[k_i]

            #if NSIDE provided then convert map
            if isinstance(self.NSIDE, int):
                if self.NSIDE != hp.npix2nside(output.size):
                    output = hp.ud_grade(output, self.NSIDE)

            return i, output

        with joblib.parallel_backend("loky"):
            jobs      = [joblib.delayed(single_run)(i) for i in np.arange(len(self.n_of_z))]
            outputs   = self.JoblibParallel(jobs)
            Npix      = hp.nside2npix(self.NSIDE) if isinstance(self.NSIDE, int) else shape[1]
            tomo_bins = np.zeros([len(self.n_of_z), Npix], dtype = np.float32)
            for o in outputs: tomo_bins[o[0], :] = o[1]

        #Cleanup tmpfile after use is done
        os.remove(path)

        return tomo_bins
    