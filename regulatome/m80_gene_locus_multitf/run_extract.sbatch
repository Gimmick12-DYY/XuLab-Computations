#!/bin/bash
#SBATCH -J m80ext
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/out/m80ext_%j.log
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python -u /work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/m80_extract.py
