from ..utils import BaseMemmapParallel, kappa_to_shear, shear_to_kappa
import numpy as np
import joblib
import gc

class MakeReducedShearShells(BaseMemmapParallel):

    def __init__(self, q = 1, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):
        '''
        Compute reduced shear as, gamma --> gamma/(1 + q*kappa). Altering q allows one to implement
        effects like magnification, which also go as a*kappa.
        '''
        
        self.q = q 
        
        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    
    def process(self, kappa_shells):
        
        
        #Check if input q is consistent with shells
        if isinstance(self.q, (float, int),):
            self.q = np.ones(kappa_shells.shape[0]) * self.q
        elif isinstance(self.q, (list, np.ndarray),):
            assert kappa_shells.shape[0] == len(self.q), "The number of shells is different from number of q values"

        zero_Bmodes = np.zeros_like(kappa_shells[0], dtype = np.float64) #To use for kappa_Bmodes, which are always zero for noiseless array
        kappa_RS    = np.zeros_like(kappa_shells,    dtype = np.float64) #Full array for reduced shear


        def add_RS(i, k):
            
            g1, g2 = kappa_to_shear(k, zero_Bmodes)
            
            #First piece is the (linear order) magnification term and the second piece is
            #the fully non-linear reduced shehar effect.
            g1 *= (1 + self.q[i] * k) / (1 - k)
            g2 *= (1 + self.q[i] * k) / (1 - k)
            
            kappa = shear_to_kappa(g1, g2)

            return i, kappa[0]

        
        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(add_RS)(i, kappa_shells[i]) for i in np.arange(kappa_shells.shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            del kappa_shells; gc.collect()

            for o in outputs: kappa_RS[o[0]] = o[1]        

            del outputs; gc.collect()

        
        return kappa_RS