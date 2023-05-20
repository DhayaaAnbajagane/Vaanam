from .Kappa import MakeKappaBins
from ..utils import MakeTomographicBins, kappa_to_shear
import numpy as np
import healpy as hp
import joblib
import multiprocessing as mp



class MakeDensityBins(MakeTomographicBins):

    def process(self, density_shells):

        super().some_function(density_shells)


class MakeShearBinsSC(MakeTomographicBins):

    def __init__(self, n_of_z, z_in_centre, z_out_edges, source_galaxy_bias):

        if isinstance(source_galaxy_bias, [float, int]):
            self.bias = np.ones(len(n_of_z)) * source_galaxy_bias

        elif isinstance(source_galaxy_bias, [list, np.ndarray]):
            assert len(n_of_z) == len(source_galaxy_bias), "The number of bins for n(z) is different from number of bias values"
            self.bias = source_galaxy_bias
        
        super().__init__(n_of_z, z_in_centre, z_out_edges)


    def process(self, kappa_shells, density_shells):

        shared_kappa = mp.RawArray('f', kappa_shells.size)
        shared_kappa = np.frombuffer(shared_kappa, dtype=np.float32).reshape(kappa_shells.shape)
        shared_kappa[:] = kappa_shells[:]; del kappa_shells

        shared_gamma1 = mp.RawArray('f', kappa_shells.size)
        shared_gamma1 = np.frombuffer(shared_kappa, dtype=np.float32).reshape(kappa_shells.shape)

        shared_gamma2 = mp.RawArray('f', kappa_shells.size)
        shared_gamma2 = np.frombuffer(shared_kappa, dtype=np.float32).reshape(kappa_shells.shape)

        shared_density = mp.RawArray('f', density_shells.size)
        shared_density = np.frombuffer(shared_density, dtype=np.float32).reshape(density_shells.shape)
        shared_density[:] = density_shells[:]; del density_shells

        zero_Bmodes = np.zeros_like(kappa_shells[0]) #To use for kappa_Bmodes, which are always zero for noiseless array

        #First convert kappa to gamma
        def convert_kappa(i):

            for k_i in range(shared_kappa.shape[0]):               
                g1, g2 = kappa_to_shear(shared_kappa[k_i], zero_Bmodes)

            return i, g1, g2

        jobs = [joblib.delayed(convert_kappa)(i) for i in np.arange(shared_kappa.shape[0])]

        with joblib.parallel_backend("loky"):
            outputs = joblib.Parallel(n_jobs = self.njobs, verbose=10)(jobs)
            
            del shared_kappa

            for o in outputs:
                shared_gamma1[o[0], :] = o[1]
                shared_gamma2[o[0], :] = o[2]
        

        def single_run(i):

            g1, g2, d = 0, 0, 0
            weights = self.n_of_z[i]

            for k_i in range(shared_gamma1.shape[0]):           
                w_i = weights[k_i] * (1 + self.b[i] * shared_density[k_i])    
                g1 += shared_gamma1[k_i]  * w_i
                g2 += shared_gamma2[k_i]  * w_i
                d  += w_i

            g1 /= d
            g2 /= d

            return i, g1, g2, d

        jobs = [joblib.delayed(single_run)(i) for i in np.arange(len(self.n_of_z))]

        with joblib.parallel_backend("loky"):
            outputs = joblib.Parallel(n_jobs = self.njobs, verbose=10)(jobs)
        
        shape = shared_gamma1.shape; del shared_gamma1, shared_gamma2,  shared_density

        g1 = np.zeros([len(self.n_of_z), shape[1]], dtype = np.float32)
        g2 = np.zeros([len(self.n_of_z), shape[1]], dtype = np.float32)
        d  = np.zeros([len(self.n_of_z), shape[1]], dtype = np.float32)
        
        for o in outputs:
            g1[o[0], :] = o[1]
            g2[o[0], :] = o[2]
            d[o[0], :]  = o[3]

        return g1, g2, d


class MakeSCNoise(object):

    def __init__(self, method = None):

        self.method = method

    def process(self, gamma1_noise, gamma2_noise, density_weights, n_map = None):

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