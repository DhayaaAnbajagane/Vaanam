#!/bin/bash
#SBATCH --job-name Cosmogrid_Maps
#SBATCH --output=/home/dhayaa/Desktop/Quijote/CosmoTest.log
#SBATCH --partition=chihway
#SBATCH --account=pi-chihway
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=40
#SBATCH --time=10:00:00
#SBATCH --mail-user=dhayaa@uchicago.edu
#SBATCH --mail-type=BEGIN,END

cd /home/dhayaa/Desktop/Quijote/MapMaker/scripts

for f in `ls /scratch/midway2/dhayaa/COSMOGRID/`
do
    for N in 2048 1024 512 256
    do
        python -u CosmoGrid.py --RunDirectory /scratch/midway2/dhayaa/COSMOGRID/${f}/ \
                               --OutDirectory /scratch/midway2/dhayaa/COSMOGRID/Y3Maps_NSIDE${N} \
                               --Nrealizations 1 --NSIDE ${N}
    done
done
