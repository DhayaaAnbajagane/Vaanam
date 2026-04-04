from ..utils import MakeTomographicBins, kappa_to_shear, shear_to_kappa
import numpy as np
import joblib
import gc, os


class MakeKappaBinsSC(MakeTomographicBins):

    def __init__(self, n_of_z, z_in_center, z_out_edges, source_galaxy_bias, 
                 NSIDE = None, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        self.bias = source_galaxy_bias #Either single number used for all shells, or a redshift-dependent number
        
        super().__init__(n_of_z, z_in_center, z_out_edges, NSIDE, n_jobs, tmp_path, max_nbytes, verbose)

        #Base class defaults to n_jobs = n_bins, but we neeed more for this task.
        self.n_jobs = n_jobs if n_jobs > 0 else os.cpu_count()
    

    def process(self, kappa_shells, density_shells):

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
            
            k      = np.load(kpath, mmap_mode = 'r')[i]
            g1, g2 = kappa_to_shear(k, np.zeros_like(k)); del k; gc.collect()

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{i}.npy'
            np.save(rpath, np.vstack([g1, g2]))

            return i

        
        oshape = (len(self.n_of_z), shape[1])
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy', np.zeros(oshape, dtype = float))
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy', np.zeros(oshape, dtype = float))
        np.save(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy', np.zeros(oshape, dtype = float))

        inds_array = np.array_split(np.arange(shape[0]), np.arange(0, shape[0], self.n_jobs)[1:])
        
        for inds in inds_array:
            
            #First convert some kappas to g1, g2 on disk
            with joblib.parallel_backend("loky"):
                self.JoblibParallel([joblib.delayed(convert_kappa)(i) for i in inds])

            g1 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy', mmap_mode = 'r+')
            g2 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy', mmap_mode = 'r+')
            d  = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy', mmap_mode = 'r+')

                
            density_shells = np.load(dpath, mmap_mode = 'r')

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

        #Now cleanup the density shells and the shear shells
        os.remove(dpath)
        os.remove(kpath)

        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma1shell.npy')
        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_gamma2shell.npy')
        os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_SC_weightshell.npy')

        return k, d
    
    # def process(self, kappa_shells, density_shells):

    #     #Check if input bias is consistent with shells
    #     if isinstance(self.bias, (float, int),):
    #         self.bias = np.ones(kappa_shells.shape[0]) * self.bias

    #     elif isinstance(self.bias, (list, np.ndarray),):
    #         assert kappa_shells.shape[0] == len(self.bias), "The number of bins for n(z) is different from number of bias values"

        
    #     assert kappa_shells.shape == density_shells.shape, f"Density shape ({density_shells.shape}) not the same as Kappa shape ({kappa_shells.shape})"
        
        
    #     shape = kappa_shells.shape
    #     kpath = self.tmp_path + '/tmp_kshells_%d.npy' % np.random.randint(2**60)
    #     np.save(kpath, kappa_shells); del kappa_shells; gc.collect()

    #     dpath = self.tmp_path + '/tmp_dshells_%d.npy' % np.random.randint(2**60)
    #     np.save(dpath, density_shells); del density_shells; gc.collect()

    #     SAVEINT = np.random.randint(2**60)

    #     #First convert kappa to gamma since source clustering needs 
    #     #to be applied to the shear field, not the convergence field.
    #     def convert_kappa(i):
            
    #         k      = np.load(kpath, mmap_mode = 'r')[i]
    #         g1, g2 = kappa_to_shear(k, np.zeros_like(k)); del k; gc.collect()

    #         rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{i}.npy'
    #         np.save(rpath, np.vstack([g1, g2]))

    #         return i


    #     #Run in parallel
    #     with joblib.parallel_backend("loky"):

    #         jobs    = [joblib.delayed(convert_kappa)(i) for i in np.arange(shape[0])]  
    #         outputs = self.JoblibParallel(jobs)

    #         assert np.concatenate(outputs).size == shape[0], "Number of outputs doesn't match number of shells"


    #     #We can free up the kappa field from disk now
    #     os.remove(kpath)


    #     #Now assemble the shear fields into tomographic bins
    #     def single_run(i):

    #         g1, g2, d = 0., 0., 0.
    #         weights = self.n_of_z[i]

    #         density = np.load(dpath, mmap_mode = 'r')
    #         for k_i in range(density.shape[0]):

    #             gamma12 = np.load(self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{k_i}.npy', mmap_mode = 'r')       
                
    #             w_i = weights[k_i] * (1 + self.bias[i] * density[k_i])
    #             g1 += gamma12[k_i, 0] * w_i
    #             g2 += gamma12[k_i, 1] * w_i
    #             d  += w_i

    #         g1 /= d
    #         g2 /= d

    #         k = shear_to_kappa(g1, g2)[0] #Only keep Emode.

    #         return i, k, d

        
    #     with joblib.parallel_backend("loky"):
    #         jobs    = [joblib.delayed(single_run)(i) for i in np.arange(len(self.n_of_z))]
    #         outputs = self.JoblibParallel(jobs)

    #         k = np.zeros([len(self.n_of_z), shape[1]], dtype = float)
    #         d = np.zeros([len(self.n_of_z), shape[1]], dtype = float)
            
    #         for o in outputs:
    #             k[o[0], :] = o[1]
    #             d[o[0], :] = o[2]

        
    #     #Now cleanup the density shells and the shear shells
    #     os.remove(dpath)
    #     for k_i in range(shape[0]):    
    #         os.remove(self.tmp_path + f'/tmp_shells_{SAVEINT}_gammashell_{k_i}.npy')

    #     return k, d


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
