from ..utils import MakeTomographicBins, kappa_to_shear, shear_to_kappa
import numpy as np
import joblib
import gc


class MakeKappaBinsSC(MakeTomographicBins):

    def __init__(self, n_of_z, z_in_center, z_out_edges, source_galaxy_bias, 
                 NSIDE = None, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        self.bias = source_galaxy_bias #Either single number used for all shells, or a redshift-dependent number
        
        super().__init__(n_of_z, z_in_center, z_out_edges, NSIDE, n_jobs, tmp_path, max_nbytes, verbose)
    

    def process(self, kappa_shells, density_shells):

        #Check if input bias is consistent with shells
        if isinstance(self.bias, (float, int),):
            self.bias = np.ones(kappa_shells.shape[0]) * self.bias

        elif isinstance(self.bias, (list, np.ndarray),):
            assert kappa_shells.shape[0] == len(self.bias), "The number of bins for n(z) is different from number of bias values"


        #First convert kappa to gamma
        #Source clustering needs to be applied to the shear field,
        #not the convergence field.
        gamma1 = np.zeros_like(kappa_shells, dtype = np.float64)
        gamma2 = np.zeros_like(kappa_shells, dtype = np.float64)

        zero_Bmodes = np.zeros_like(kappa_shells[0], dtype = np.float64) #To use for kappa_Bmodes, which are always zero for noiseless array


        def convert_kappa(i, k):
            
            g1, g2 = kappa_to_shear(k, zero_Bmodes)

            return i, g1, g2


        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(convert_kappa)(i, kappa_shells[i]) for i in np.arange(kappa_shells.shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            #from tqdm import tqdm
            #outputs = [convert_kappa(i, kappa_shells[i]) for i in tqdm(np.arange(kappa_shells.shape[0]))]
            del kappa_shells; gc.collect()

            for o in outputs:
                gamma1[o[0], :] = o[1]
                gamma2[o[0], :] = o[2]
        

            del outputs; gc.collect()

        #Now assemble the shear fields into tomographic bins
        def single_run(i):

            g1, g2, d = 0., 0., 0.
            weights = self.n_of_z[i]

            for k_i in range(gamma1.shape[0]):           
                w_i = weights[k_i] * (1 + self.bias[i] * density_shells[k_i])    
                g1 += gamma1[k_i]  * w_i
                g2 += gamma2[k_i]  * w_i
                d  += w_i

            g1 /= d
            g2 /= d

            k = shear_to_kappa(g1, g2)[0] #Only keep Emode.

            return i, k, d

        
        with joblib.parallel_backend("loky"):
            jobs    = [joblib.delayed(single_run)(i) for i in np.arange(len(self.n_of_z))]
            outputs = self.JoblibParallel(jobs)
        
            shape   = gamma1.shape; del gamma1, gamma2, density_shells

            k = np.zeros([len(self.n_of_z), shape[1]], dtype = np.float64)
            d = np.zeros([len(self.n_of_z), shape[1]], dtype = np.float64)
            
            for o in outputs:
                k[o[0], :] = o[1]
                d[o[0], :] = o[2]

        return k, d


class MakeSCNoise(object):

    def __init__(self, method = None):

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
