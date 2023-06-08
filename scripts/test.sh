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

#module load python
#conda activate /scratch/midway2/dhayaa/My_env/analysis

#Hacking way to get fpack to work again :/
PATH=$PATH:/home/dhayaa/Desktop/DECADE/cfitsio-4.0.0/

# export PYTHONPATH=$PYTHONPATH:/home/dhayaa/Desktop/Quijote/Pylians3/library
export PYTHONPATH=$PYTHONPATH:/home/dhayaa/Desktop/Quijote/lfi_project/scripts/
export PYTHONPATH=$PYTHONPATH:/home/dhayaa/Desktop/Quijote/BornRaytrace

# export BASH_SCRIPTS_DIR=/home/dhayaa/Nbody_simulations/SimMaker/bash_scripts/
export CONFIG_PATH=/home/dhayaa/Desktop/Quijote/SimMaker/Survey_configs/


#python SimMaker/DoBaryonification.py   --InputDir $dir/pkdgrav_output --OutputDir $dir/pkdgrav_output --Name testprofiler_NotModular

for f in `ls /scratch/midway2/dhayaa/COSMOGRID/`
do
    python -u CosmoGrid.py --RunDirectory /scratch/midway2/dhayaa/COSMOGRID/${f}/
done
