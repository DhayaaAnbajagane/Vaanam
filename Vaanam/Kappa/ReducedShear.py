from ..utils import BaseMemmapParallel, kappa_to_shear, shear_to_kappa
import numpy as np, healpy as hp
import joblib
import gc, os

__all__ = ['MakeReducedShearShells', 'MakeBandLimitedShells']

class MakeReducedShearShells(BaseMemmapParallel):

    def __init__(self, q_mag = 0, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):
        '''
        Compute reduced shear as, gamma --> gamma/(1 + q*kappa). Altering q allows one to implement
        effects like magnification, which also go as a*kappa.
        '''
        
        self.q = q_mag
        
        super().__init__(n_jobs, tmp_path, max_nbytes, verbose)

    
    def process(self, kappa_shells):
        
        
        #Check if input q is consistent with shells
        if isinstance(self.q, (float, int),):
            self.q = np.ones(kappa_shells.shape[0]) * self.q
        elif isinstance(self.q, (list, np.ndarray),):
            assert kappa_shells.shape[0] == len(self.q), "The number of shells is different from number of q values"

        shape = kappa_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, kappa_shells); del kappa_shells; gc.collect()

        SAVEINT = np.random.randint(2**60)

        def add_RS(i):
            
            #Always use Emode = kappa, and Bmode = 0
            k      = np.load(path, mmap_mode = 'r')[i]
            g1, g2 = kappa_to_shear(k, np.zeros_like(k, dtype = float))
            
            #First piece is the (linear order) magnification term and the second piece is
            #the fully non-linear reduced shear effect.
            g1 *= (1 + self.q[i] * k) / (1 - k)
            g2 *= (1 + self.q[i] * k) / (1 - k)

            kappa = shear_to_kappa(g1, g2)

            rpath = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{i}.npy'
            np.save(rpath, kappa[0])
            
            return i

        
        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(add_RS)(i) for i in np.arange(shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            kappa   = np.zeros(shape, dtype = float)
            for o in outputs: 
                rpath    = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{o}.npy'
                kappa[o] = np.load(rpath, mmap_mode = 'r')
                os.remove(rpath)

            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)
        
        return kappa
    

class MakeBandLimitedShells(BaseMemmapParallel):
    
    def process(self, kappa_shells):
        
        
        shape = kappa_shells.shape
        path  = self.tmp_path + '/tmp_shells_%d.npy' % np.random.randint(2**60)
        np.save(path, kappa_shells); del kappa_shells; gc.collect()

        SAVEINT = np.random.randint(2**60)

        def add_RS(i):
            
            #Always use Emode = kappa, and Bmode = 0
            k      = np.load(path, mmap_mode = 'r')[i]
            alm    = hp.map2alm(k, use_pixel_weights = True)
            m_band = hp.alm2map(alm, nside = hp.npix2nside(k.size))
            rpath  = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{i}.npy'
            np.save(rpath, m_band)
            
            return i

        
        #Run in parallel
        with joblib.parallel_backend("loky"):

            jobs    = [joblib.delayed(add_RS)(i) for i in np.arange(shape[0])]  
            outputs = self.JoblibParallel(jobs)
            
            kappa   = np.zeros(shape, dtype = float)
            for o in outputs: 
                rpath    = self.tmp_path + f'/tmp_shells_{SAVEINT}_RSshell_{o}.npy'
                kappa[o] = np.load(rpath, mmap_mode = 'r')
                os.remove(rpath)

            del outputs; gc.collect()

        #Cleanup tmpfile after use is done
        os.remove(path)
        
        return kappa