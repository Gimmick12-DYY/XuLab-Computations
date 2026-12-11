#!/bin/bash
#SBATCH -J m73q
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq/out/m73q_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq
M73_QUICK=1 /work/users/d/y/dyy12/conda/envs/cobinding/bin/python m73.py
