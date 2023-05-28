import numpy as np
import matplotlib.pyplot as plt
import sys, subprocess as sp

sys.path.insert(0, '/home/dhayaa/Desktop/Quijote/')
sys.path.insert(0, '/home/dhayaa/Desktop/Quijote/Sim2Stat/')

import glob
import healpy as hp
from astropy.io import fits
import yaml

import argparse

from MapMaker.Kappa import Kappa

my_parser = argparse.ArgumentParser()

my_parser.add_argument('--RunDirectory', action='store', type = str, required = True)

args = vars(my_parser.parse_args())


#Load shells + params
f = np.load(args['RunDirectory'] + '/compressed_shells.npz')
d = np.array(f['shells'], dtype = np.float32)

#Convert from particle counts to overdensity
for i in range(d.shape[0]):
    d[i] = d[i]/np.mean(d[i]) - 1

z_bin_edges = np.concatenate([f['shell_info']['lower_z'], [f['shell_info']['upper_z'][-1]]])

#Load astro params
with open(args['RunDirectory'] + 'params.yml', 'r') as file:
    params = yaml.safe_load(file)

#Make convergence shells from density shells
X = Kappa.MakeKappaShells(params['Om'], params['H0']/100, params['w0'], z_bin_edges, njobs = 40)
k = X.process(d)

del d #delete density shells for space.


#Load redshift distributions
Nz = np.loadtxt('/home/dhayaa/Desktop/Quijote/SimMaker/Survey_configs/DES_Y3.txt')

n_of_z = np.zeros(len(Nz)).reshape(4, -1)
for ix in range(4):
    mask = np.where(Nz[:, 0] == ix)[0]
    z_in_center = Nz[mask, 1]
    n_of_z[ix]  = Nz[mask, 2]
    
#Make convergence bins according to DES Y3
X = Kappa.MakeKappaBins(n_of_z, z_in_center, z_bin_edges)
k = X.process(k)

np.save(args['RunDirectory'] + '/KappaMaps_DESY3', k)