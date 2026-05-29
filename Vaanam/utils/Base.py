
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

    def __init__(self, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        '''
        Base class for initializing parallel functions with memory mapping
        '''

        self.n_jobs      = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()
        self.tmp_path    = os.environ['TMPDIR'] if tmp_path is None else tmp_path; print("TMP_PATH IS NOW", self.tmp_path) #Path to use for memmapping
        self.max_nbytes  = max_nbytes
        self.verbose     = verbose

    def JoblibParallel(self, jobs):

       Runner = joblib.Parallel(n_jobs      = self.n_jobs, 
                                verbose     = self.verbose, 
                                max_nbytes  = self.max_nbytes, #Max size before we start using memory mapping
                                temp_folder = self.tmp_path, #Temporary path used to store memmaped array
                                mmap_mode   = 'r')  #explicitly ask for 'r' mode so passed array can never be written into in parallel
       
       return Runner(jobs)
    

class MakeTomographicBins(BaseMemmapParallel):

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
    