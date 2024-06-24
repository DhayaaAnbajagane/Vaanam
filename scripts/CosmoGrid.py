import numpy as np
import matplotlib.pyplot as plt
import sys, os, subprocess as sp
import joblib

sys.path.insert(0, '/home/dhayaa/Desktop/Quijote/')
sys.path.insert(0, '/home/dhayaa/Desktop/Quijote/Sim2Stat/')

import glob
import gc
import healpy as hp
from astropy.io import fits
import yaml

import healpy as hp
hp.disable_warnings() #Remove annoying "warnings" :P

import argparse

from MapMaker.Kappa import Kappa, SourceClustering as SC, ReducedShear as RS
from MapMaker.utils import rotate_map, rotate_like_des, kappa_to_shear, RotateMaps

my_parser = argparse.ArgumentParser()

my_parser.add_argument('--RunDirectory',  action='store', type = str, required = True)
my_parser.add_argument('--OutDirectory',  action='store', type = str, required = True)
my_parser.add_argument('--Nrealizations', action='store', type = int, default  = 1) #Number of noise realizations per run
my_parser.add_argument('--NSIDE',         action='store', type = int, default  = 2048) #Number of noise realizations per run
my_parser.add_argument('--Noiseless',     action='store_true', default = False) #Add noise or no?
my_parser.add_argument('--SC',            action='store_true', default = False) #Add SourceClustering or no?
my_parser.add_argument('--RS',            action='store_true', default = False) #Add ReducedShear or no?
my_parser.add_argument('--BandLimit',     action='store_true', default = False) #Make maps with some fixed l_max?
my_parser.add_argument('--b_SC',          action='store', type = float, default = 1) #Source galaxy bias

args = vars(my_parser.parse_args())

#Make sure the output directory exists
os.makedirs(args['OutDirectory'], exist_ok = True)

#Print args for debugging state
print('-------INPUT PARAMS----------')
for p in args.keys():
    print('%s : %s'%(p.upper(), args[p]))
print('-----------------------------')
print('-----------------------------')

#First unpack all tar files
tar_filelist = glob.glob(args['RunDirectory'] + '/*tar.gz')
for t in tar_filelist:
    sp.run('tar -xzf %s -C %s' % (t, args['RunDirectory']), shell = True)

run_name = os.path.basename(os.path.dirname(tar_filelist[0])) #Get path name

#Load shells + params
f = np.load(args['RunDirectory'] + '/compressed_shells.npz')
d = np.array(f['shells'], dtype = np.float32)
d = np.array([hp.ud_grade(dd, args['NSIDE']) for dd in d])

#Convert from particle counts to overdensity
for i in range(d.shape[0]):
    d[i] = d[i]/np.mean(d[i]) - 1

z_bin_edges = np.concatenate([f['shell_info']['lower_z'], [f['shell_info']['upper_z'][-1]]])

del f

#Load astro params
with open(args['RunDirectory'] + 'params.yml', 'r') as file:
    params = yaml.safe_load(file)

#Make convergence shells from density shells
X = Kappa.MakeKappaShells(params['Om'], params['H0']/100, params['w0'], z_bin_edges, n_jobs = -1, max_nbytes = 10)
k = X.process(d)


#delete density shells for space. 
#Keep them if you need to do sourceclustering or reducedshear
if not args['SC']: del d


#Load redshift distributions
Nz = np.loadtxt('/home/dhayaa/Desktop/Quijote/SimMaker/Survey_configs/DES_Y3.txt')


n_of_z = np.zeros(len(Nz)).reshape(4, -1)
for ix in range(4):
    mask = np.where(Nz[:, 0] == ix)[0]
    z_in_center = Nz[mask, 1]
    n_of_z[ix]  = Nz[mask, 2]
    

if args['BandLimit']:
    print("DOING BandLimit")
    k = RS.MakeReducedShearShells(q = 0, n_jobs = 20).process(k)
    
elif args['RS']:
    print("DOING RS")
    k = RS.MakeReducedShearShells(q = 1, n_jobs = 20).process(k)
    

if args['SC']:
    print("DOING SC")
    X = SC.MakeKappaBinsSC(n_of_z, z_in_center, z_bin_edges, source_galaxy_bias = args['b_SC'], NSIDE = args['NSIDE'], n_jobs = -1, max_nbytes = 10)
    k, d = X.process(k, d)
        
else:
    #Make convergence bins according to DES Y3
    X = Kappa.MakeKappaBins(n_of_z, z_in_center, z_bin_edges, NSIDE = args['NSIDE'])
    k = X.process(k)



Mask = hp.read_map('/project/chihway/dhayaa/kNN/DES_Data/Mask_DESY3_N1024.fits', dtype = bool, field = None)
Mask = hp.ud_grade(Mask, args['NSIDE']) #Convert to whatever NSIDE needed

#Load noise for DES 
NoiseRunner = []
for bin_ind in range(4):
    
    cat = np.load('/project/chihway/dhayaa/kNN/DES_Data/catalog_bin%d.npy' % bin_ind) #Load metacal catalog
    
    tmp = Kappa.MakeMapFromCat(cat['ra'], cat['dec'], cat['e1'], cat['e2'], cat['w'], NSIDE = args['NSIDE'])
    NoiseRunner.append(tmp)

del cat

#Save the indices
np.save(args['OutDirectory'] + '/Indices', np.where(Mask)[0])

def k2s(M):
    
    e1, e2 = np.zeros_like(M), np.zeros_like(M)
    zero = np.zeros_like(M[0, 0])
    for m in range(M.shape[0]):
        for b in range(M.shape[1]):
            
            e1[m, b], e2[m, b] = kappa_to_shear(M[m, b], zero)
            
    return e1, e2


if args['RunDirectory'][-1] == '/':
    seed = args['RunDirectory'][-5:-1]
else:
    seed = args['RunDirectory'][-4:]
    
rng = np.random.default_rng(seed = int(seed))


rotated_e1 = []
rotated_e2 = []
rotated_d  = []
for i in range(args['Nrealizations']):
    
    if i > 0:
        rot_angles = rng.random(3)*180
        k_tmp = rotate_map(k, rot_angles, args['NSIDE'], flip=False)
    else:
        k_tmp = k * 1
        
    rotated_k = RotateMaps(rotate_like_des, 4, n_jobs = 4, max_nbytes = 1e9).process(k_tmp)
    res = k2s(rotated_k)
    rotated_e1.append(res[0])
    rotated_e2.append(res[1])
    
    if args['SC']: 
        
        if i > 0:
            d_tmp = rotate_map(d, rot_angles, args['NSIDE'], flip=False)
        else:
            d_tmp = d * 1

        res = RotateMaps(rotate_like_des, 4, n_jobs = 4, max_nbytes = 1e9).process(d)
        rotated_d.append(res)


rotated_e1 = np.array(rotated_e1)
rotated_e2 = np.array(rotated_e2)
rotated_d  = np.array(rotated_d)


noise_seeds = rng.integers(0, 2**60, args['Nrealizations'] * 4).reshape(args['Nrealizations'], 4)
def CutoutRunner(i, j):
    
    Out  = np.zeros([4, 2, np.sum(Mask)], dtype = np.float32)
    nrng = np.random.default_rng(noise_seeds[i, j])
    for b in range(4):
        e1_tmp, e2_tmp =  rotated_e1[i, j, b].copy(), rotated_e2[i, j, b].copy()
        
        if args['Noiseless'] == False:
            N = NoiseRunner[b].process(nrng.integers(2**60), norand = False)
            if args['SC']: N = SC.MakeSCNoise().process(N[0], N[1], rotated_d[i, j, b])
            e1_tmp += N[0]
            e2_tmp += N[1]

        e1_tmp -= np.mean(e1_tmp[Mask])
        e2_tmp -= np.mean(e2_tmp[Mask])

        Out[b, 0] = e1_tmp[Mask]
        Out[b, 1] = e2_tmp[Mask]

    np.save(args['OutDirectory'] + '/ShearMaps_DESY3_%s_ncut%d_nreal%s' % (run_name, j, i), Out)
    
with joblib.parallel_backend("loky"):
    
    i_real = np.tile(np.arange(args['Nrealizations']), 4)
    j_cut  = np.repeat(np.arange(4),  args['Nrealizations'])
    
    print(i_real)
    print(j_cut)
    
    jobs    = [joblib.delayed(CutoutRunner)(i, j) for i, j in zip(i_real, j_cut)]
    joblib.Parallel(n_jobs = -1, verbose = 10)(jobs)
