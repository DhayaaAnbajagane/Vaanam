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

#source bashprofile_midway2.sh

sim_type=Quijote_TEST
run_num=0


dir=/scratch/midway2/dhayaa/Quijote_TEST/0/


#python SimMaker/DoBaryonification.py   --InputDir $dir/pkdgrav_output --OutputDir $dir/pkdgrav_output --Name testprofiler_NotModular

python -u CosmoGrid.py --RunDirectory /scratch/midway2/dhayaa/COSMOGRID/run_0000/
#-m cProfile -s cumtime

#/project2/chihway/dhayaa/baryon_maps

#STEP 3 --- Make output dir and convert the density shells to kappa shells
#for i in 1 2 3 4;
#do
#    python SimMaker/DoBaryonification.py   --InputDir $dir/pkdgrav_output --OutputDir $dir/pkdgrav_output --Name Fid_eoff${i} --epsilon_max_Offset ${i}
#done

#for i in 5 8 10;
#do
#    python SimMaker/DoBaryonification.py   --InputDir $dir/pkdgrav_output --OutputDir $dir/pkdgrav_output --Name Fid_ecut${i} --epsilon_max_Cutout ${i}
#done

#for i in 0.05 0.1 0.15 0.25 0.5 1 2;
#do
#    python SimMaker/DoBaryonification.py   --InputDir $dir/pkdgrav_output --OutputDir $dir/pkdgrav_output --Name Fid_pscale${i} --pixel_scale_factor ${i}
#done
