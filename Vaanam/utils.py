import numpy as np
import healpy as hp
from scipy import interpolate
import joblib, os, gc
from astropy import units as u
from astropy.cosmology import FlatwCDM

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

    nz_input  = interpolate.interp1d(z_in_center, nz_input, kind = 'cubic', bounds_error = False, fill_value = 0.)
    nz_output = nz_input(z_out_edges[1:]) * np.diff(z_out_edges)
    nz_output /= np.sum(nz_output)

    return nz_output


def kappa_to_shear(kappaE, kappaB, lmax = None):
    """
    Provide E modes and B modes of specific kappa map
    Returns gamma1 and gamma2. Uses KS inversion
    """

    NSIDE = hp.npix2nside(kappaE.size)
    lmax  = 2*NSIDE if lmax is None else lmax

    ell, emm = hp.Alm.getlm(lmax=lmax)

    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        alms   = hp.map2alm(kappaE, lmax=lmax, pol=False, use_pixel_weights = True, iter = 0)
        kalmsE = alms/(ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

        alms   = hp.map2alm(kappaB, lmax=lmax, pol=False, use_pixel_weights = True, iter = 0)
        kalmsB = alms/(ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

    #Set monopole terms to 0
    kalmsE[ell == 0] = 0.0
    kalmsB[ell == 0] = 0.0

    #First entry of kalmsE is a dummy entry. Just need 2nd two entries of E and B modes
    _, gamma1, gamma2 = hp.alm2map([kalmsE,kalmsE,kalmsB], nside = NSIDE, lmax  = lmax, pol=True)

    return gamma1, gamma2


def shear_to_kappa(gamma1, gamma2, lmax = None):

    '''
    Takes in g1 and g2 maps and returns kappa alms (unsmoothed).
    g1 and g2 needs to be masked before passing in.
    '''

    NSIDE = hp.npix2nside(gamma1.size)
    lmax  = 2*NSIDE if lmax is None else lmax

    KQU_masked_maps = [gamma1, gamma1, gamma2] #First entry is a dummy. Need only 2nd and 3rd.

    alms = hp.map2alm(KQU_masked_maps, lmax=lmax, pol=True)
    ell, emm = hp.Alm.getlm(lmax=lmax)

    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        almsE = alms[1] * (ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5
        almsB = alms[2] * (ell * (ell + 1.) / (ell + 2.) / (ell - 1)) ** 0.5

    #set monopole and dipole to 0
    almsE[ell < 2] = 0.0
    almsB[ell < 2] = 0.0

    E_map = hp.alm2map(almsE, nside = NSIDE, lmax = lmax, pol=False)
    B_map = hp.alm2map(almsB, nside = NSIDE, lmax = lmax, pol=False)
    
    return E_map, B_map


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

        super().__init__(n_jobs, tmp_path, max_nbytes,  verbose)

        self.NSIDE       = NSIDE
        self.n_of_z      = n_of_z
        self.z_in_center = z_in_center
        self.z_out_edges = z_out_edges
        self.n_jobs      = len(n_of_z) if len(n_of_z) < n_jobs else n_jobs #Don't want to run more processes than tomo bins
        self.n_of_z      = np.array([integrated_weights(self.n_of_z[i], z_in_center, z_out_edges) for i in range(len(self.n_of_z))]) #Integrated nz within our bin widths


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
    
    
class RotateMaps(BaseMemmapParallel):

    def __init__(self, rotator, Nrots, n_jobs = -1, tmp_path = None, max_nbytes = 1e9, verbose = 10):

        '''
        rotator: function that takes maps and an index for rotation number
        '''

        n_jobs = n_jobs if n_jobs > 0 else joblib.externals.loky.cpu_count()

        super().__init__(n_jobs, tmp_path, max_nbytes,  verbose)

        self.rotator = rotator
        self.Nrots   = Nrots


    def process(self, shells):

        def single_run(i):

            return i, self.rotator(shells, i)

        with joblib.parallel_backend("loky"):
            jobs      = [joblib.delayed(single_run)(i) for i in range(self.Nrots)]
            outputs   = self.JoblibParallel(jobs)
            rot_maps  = np.zeros([self.Nrots, shells.shape[0], shells.shape[1]], dtype = np.float32)
            for o in outputs: rot_maps[o[0], :] = o[1]

        return rot_maps
    

def process_pkdgrav_halos(halos, OmegaM, h, w0, Boxsize_Mpc):

    cosmo_fiducial = FlatwCDM(H0= h * 100. * u.km / u.s / u.Mpc, Om0 = OmegaM, w0 = w0)

    rho_crit       = cosmo_fiducial.critical_density(0).to(u.Msun/ u.Mpc ** 3)
    Lbox           = Boxsize_Mpc * u.Mpc

    #Sim units for particle mass already have 1/Nparticle and omega_M factors in them. 
    #We save particle mass in units of Msun (not Msun/h)
    particle_mass  = (rho_crit * Lbox**3).value

    t       = np.float64
    Catalog = np.zeros(len(halos), dtype = [('M', t), ('rhalf', t), ('x', t), ('y', t), ('z', t)])

    #Positions go from -0.5 < r < 0.5 in box units.
    #Need to transform to Mpc/h units, 0 < r < L_box
    #All distances are comoving Mpc (not Mpc/h)
    halo_center = Boxsize_Mpc * (halos["rPot"] + halos["rcen"] + 0.5)
    halo_center = np.array(halo_center)
    Catalog['x'] = halo_center[:,0]
    Catalog['y'] = halo_center[:,1]
    Catalog['z'] = halo_center[:,2]

    Catalog['rhalf'] = Boxsize_Mpc * halos["rMax"] #In Mpc (NOT Mpc/h)
    Catalog['M']     = halos['fMAss']*particle_mass #In Msun (NOT Msun/h) 

    return Catalog


def rotate_map(maps, rot_angles, nside, flip=False):
    
    alpha, delta = hp.pix2ang(nside, np.arange(maps.shape[1]))
    rot = hp.rotator.Rotator(rot=rot_angles, deg=True)
    rot_alpha, rot_delta = rot(alpha, delta)
    if flip:
        rot_i = hp.ang2pix(nside, np.pi - rot_alpha, rot_delta)
    else:
        rot_i = hp.ang2pix(nside, rot_alpha,         rot_delta)
    rot_map = np.zeros_like(maps)
    rot_map[:, rot_i] =  maps[:, np.arange(maps.shape[1])]
    return rot_map

def rotate_like_des(maps, rot_number):
    
    NSIDE = hp.npix2nside(maps.shape[1])

    if rot_number == 0:
        pass
    elif rot_number == 1:
        maps = rotate_map(maps, [180, 0, 0], NSIDE, flip=False)
    elif rot_number == 2:
        maps = rotate_map(maps, [90, 0, 0],  NSIDE, flip=True)
    elif rot_number == 3:
        maps = rotate_map(maps, [270, 0, 0], NSIDE, flip=True)

    return maps


class MakeGaussMaps:

    def __init__(self, Cls, NSIDE, seed, correlated = False, lmax = None):

        if correlated == True:
            assert len(Cls.shape) == 3, "Need to provide matrix of Cls if you want correlations"
        else:
            if len(Cls.shape) == 2: 
                N   = len(Cls)
                Cls = np.einsum('ij,jl,jk -> ikl', np.eye(N), Cls, np.eye(N))
            else:
                assert len(Cls.shape) == 2, "Provide 2D array of Cls (not Matrix) if you don't want correlated Gauss maps"

        self.Cls        = np.array(Cls)
        self.Nmaps      = len(self.Cls)
        self.NSIDE      = NSIDE
        self.lmax       = lmax if lmax is not None else 2*NSIDE
        self.seed       = seed

        if lmax is None: print(f"lmax not provided, defaulting to 2NSIDE = {2*NSIDE}")

    def go(self):

        alms_size = hp.sphtfunc.Alm.getsize(lmax = self.NSIDE)

        T   = np.zeros([self.Nmaps, self.Nmaps, self.lmax + 1])

        #Need to specify the first amplitude before we start
        T[0, 0] = np.sqrt(self.Cls[0, 0])

        #Get alm amplitudes
        for i in range(1, self.Nmaps):
            for j in range(i + 1):

                T[i, j] = self.Cls[i, j] * 1

                for k in range(j): T[i, j] -= T[i, k]*T[j, k]

                T[j, i] = T[i, j] * 1

                with np.errstate(invalid = 'ignore', divide = 'ignore'):
                    if i > j:
                        T[i, j] /= T[j, j]
                    elif i == j:
                        T[i, j] = np.sqrt(T[i, j])
                    else:
                        raise ValueError("Somehow i > j (%d > %d). Should not happen"%(i, j))

        seeds = np.random.default_rng(seed = self.seed).integers(0, 2**63, size = 2)
        real  = np.random.default_rng(seed = seeds[0]).normal(size = alms_size * self.Nmaps)
        imag  = np.random.default_rng(seed = seeds[1]).normal(size = alms_size * self.Nmaps)

        z  = real + 1j*imag
        z  = z.reshape(self.Nmaps, alms_size)
        z -= np.average(z, axis = 1)[:, None] #Force <z> = 0
        z /= np.sqrt(np.average(z * np.conjugate(z), axis = 1))[:, None] #Force <z^2> = 1. This makes real and imag parts have var = 0.5

        alms = np.zeros([self.Nmaps, alms_size], dtype = np.complex128)

        l, m = hp.sphtfunc.Alm.getlm(self.lmax)
        
        for i in range(self.Nmaps):
            for j in range(i + 1):
                alms[i] += hp.sphtfunc.almxfl(z[j], T[i][j])

        alms = np.where(np.isfinite(alms), alms, 0) #Do some cleanup in case some entries were weird
        alms = np.where(m == 0, np.sqrt(2)*alms.real + 0*1j, alms) #zero out the imag part of m = 0 mode. Rescale real part so it compensates for missing imaginary mode.
        maps = np.zeros([self.Nmaps, hp.nside2npix(self.NSIDE)], dtype = np.float64)

        for i in range(self.Nmaps):
            maps[i] = hp.alm2map(alms[i], nside=self.NSIDE, lmax = self.lmax)

        return maps