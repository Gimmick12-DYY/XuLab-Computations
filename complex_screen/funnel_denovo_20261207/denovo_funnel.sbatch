#!/bin/bash
#SBATCH -J dnfunnel
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/complex_screen/funnel_denovo_20261207/logs/%x_%j.out
# De novo motif layer funnel (denovo_funnel.py). usage: sbatch denovo_funnel.sbatch
cd /work/users/d/y/dyy12/XuLab/complex_screen/funnel_denovo_20261207 && python denovo_funnel.py 8
