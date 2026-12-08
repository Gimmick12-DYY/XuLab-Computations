#!/bin/bash
#SBATCH -J m65bnrf1
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m65b_fc50_table/out/m65b_nrf1_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m65b_fc50_table
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m65b_nrf1_summary.py
