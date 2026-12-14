#!/bin/bash
#SBATCH -J m80plot
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 0:20:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/out/m80plot_%j.log
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python -u /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/m80_plot.py
