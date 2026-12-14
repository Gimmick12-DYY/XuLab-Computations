#!/bin/bash
#SBATCH -J m80sel
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/out/m80sel_%j.log
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python -u /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/m80_select.py
